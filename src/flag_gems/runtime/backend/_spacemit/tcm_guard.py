# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""In-process TCM guard for the SpacemiT K3 backend.

Why this exists
---------------
The K3 exposes eight 384 KB TCM blocks (``/dev/tcm_sync_mem``) shared by
every process on the card.  spine-triton binds each compiled kernel to a
fixed ``tcm_id`` and acquires that block at launch, releasing it when the
launch finishes, so a healthy process holds nothing between calls.  A process
that dies without unwinding (SIGABRT from spine-opt, ``kill -9``, a crashing
pytest worker) leaves its block marked acquired forever, and every later
kernel compiled for that id dies with::

    spineTcmAcquire failed for tcm_id=N

Because the id is baked in at compile time, one leaked block takes out a
whole class of kernels no matter how many other blocks are free.

What this module does
---------------------
``install()`` is called from ``_spacemit/__init__.py`` once the spine-triton
backend is selected; everywhere else it is a no-op:

* reap once at import - force-release blocks whose owning thread is gone, so
  a fresh process heals debris left by an earlier crash;
* reap periodically in a daemon thread (every 30 s, disable with
  ``FLAGGEMS_SPACEMIT_TCM_REAPER=0``) - a long-lived process heals the card
  while other processes die;
* release our own blocks at exit through ``atexit`` - a clean exit never
  leaves debris behind;
* optional signal chaining (off by default, enable with
  ``FLAGGEMS_SPACEMIT_TCM_SIGNAL_GUARD=1``) that releases our own blocks on
  SIGABRT/SIGTERM before re-raising.  It stays off because pytest's
  faulthandler owns those signals and a second handler would cost the crash
  traceback.

Every entry point fails open: a missing library, an unexpected ABI or a
ctypes error returns ``0``/``[]`` and never raises.  ``FLAGGEMS_SPACEMIT_TCM_GUARD=0``
turns the whole module off.

Diagnostics::

    python -c "from flag_gems.runtime.backend._spacemit import tcm_guard as g; print(g.format_status())"
"""

from __future__ import annotations

import atexit
import ctypes
import os
import signal
import threading
import time

__all__ = [
    "available",
    "layout",
    "blocks",
    "held",
    "dead_held",
    "reap_dead",
    "release_owned",
    "status",
    "format_status",
    "install",
    "uninstall",
]

_ENV_GUARD = "FLAGGEMS_SPACEMIT_TCM_GUARD"
_ENV_REAPER = "FLAGGEMS_SPACEMIT_TCM_REAPER"
_ENV_SIGNAL = "FLAGGEMS_SPACEMIT_TCM_SIGNAL_GUARD"
_ENV_VERBOSE = "FLAGGEMS_SPACEMIT_TCM_VERBOSE"
_ENV_INTERVAL = "FLAGGEMS_SPACEMIT_TCM_REAPER_INTERVAL"

_LIB_CANDIDATES = ("libspine_tcm.so.3", "libspine_tcm.so")
# Sanity window for the runtime layout: refuse to touch anything that does
# not look like the K3 pool (8 x 384 KB) so a foreign lib cannot make us
# force-release random blocks.
_MIN_BLK_SIZE = 64 * 1024
_MAX_BLK_SIZE = 16 * 1024 * 1024
_MAX_BLK_NUM = 64
_DEFAULT_INTERVAL = 30.0
_REAPER_NAME = "flag-gems-tcm-reaper"

_STATE_LOCK = threading.RLock()


class _MemInfo(ctypes.Structure):
    _fields_ = [
        ("blk_size", ctypes.c_size_t),
        ("blk_num", ctypes.c_size_t),
        ("is_fake_tcm", ctypes.c_int),
    ]


class _BlkInfo(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("va", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("phys", ctypes.c_uint64),
        ("aff", ctypes.c_uint64),
        ("owner_tid", ctypes.c_int),
        ("is_acquired", ctypes.c_int),
    ]


class _Runtime:
    """Lazily bound ctypes wrapper; ``lib`` is None when unavailable."""

    def __init__(self):
        self.lib = None
        self.load_error = None
        self._loaded = False

    def load(self):
        if self._loaded:
            return self.lib
        self._loaded = True
        for name in _LIB_CANDIDATES:
            try:
                lib = ctypes.CDLL(name)
            except OSError as exc:  # pragma: no cover - depends on host
                self.load_error = str(exc)
                continue
            try:
                lib.spine_tcm_runtime_layout_info.argtypes = [
                    ctypes.POINTER(_MemInfo)
                ]
                lib.spine_tcm_runtime_layout_info.restype = ctypes.c_int
                lib.spine_tcm_runtime_mem_info.argtypes = [
                    ctypes.c_int,
                    ctypes.POINTER(_BlkInfo),
                ]
                lib.spine_tcm_runtime_mem_info.restype = ctypes.c_int
                lib.spine_tcm_runtime_mem_force_release.argtypes = [ctypes.c_int]
                lib.spine_tcm_runtime_mem_force_release.restype = ctypes.c_int
                mi = _MemInfo()
                if lib.spine_tcm_runtime_layout_info(ctypes.byref(mi)) != 0:
                    self.load_error = "layout_info failed"
                    continue
                if not (0 < mi.blk_num <= _MAX_BLK_NUM):
                    self.load_error = f"unexpected blk_num={mi.blk_num}"
                    continue
                if not (_MIN_BLK_SIZE <= mi.blk_size <= _MAX_BLK_SIZE):
                    self.load_error = f"unexpected blk_size={mi.blk_size}"
                    continue
            except AttributeError as exc:
                self.load_error = str(exc)
                continue
            self.lib = lib
            self.load_error = None
            break
        return self.lib


_RT = _Runtime()
_tids_cache = (0.0, frozenset())
_freed_total = 0
_install_state = {"installed": False, "atexit": None, "thread": None,
                  "stop": None, "signals": {}}


def _enabled() -> bool:
    return os.environ.get(_ENV_GUARD, "1") != "0"


def _verbose() -> bool:
    return os.environ.get(_ENV_VERBOSE, "0") == "1"


def _log(msg: str) -> None:
    if _verbose():
        print(f"[tcm_guard] {msg}", flush=True)


def available() -> bool:
    """True when a usable K3 TCM runtime is bound."""
    if not _enabled():
        return False
    return _RT.load() is not None


def layout():
    """Return ``(blk_size, blk_num)`` or ``(0, 0)`` when unavailable."""
    if not available():
        return (0, 0)
    mi = _MemInfo()
    if _RT.lib.spine_tcm_runtime_layout_info(ctypes.byref(mi)) != 0:
        return (0, 0)
    return (int(mi.blk_size), int(mi.blk_num))


def _own_tids() -> set:
    try:
        return {int(t) for t in os.listdir(f"/proc/{os.getpid()}/task")}
    except OSError:
        return set()


def live_tids(max_age: float = 1.0) -> frozenset:
    """Thread ids that currently exist anywhere on the card (cached)."""
    global _tids_cache
    now = time.monotonic()
    stamp, cached = _tids_cache
    if now - stamp <= max_age and cached:
        return cached
    tids = set()
    try:
        pids = os.listdir("/proc")
    except OSError:
        return frozenset()
    for pid in pids:
        if not pid.isdigit():
            continue
        try:
            tids.update(int(t) for t in os.listdir(f"/proc/{pid}/task"))
        except OSError:
            continue
    cached = frozenset(tids)
    _tids_cache = (now, cached)
    return cached


def blocks():
    """Snapshot of every block as dicts (empty when unavailable)."""
    if not available():
        return []
    out = []
    blk_num = layout()[1]
    for i in range(blk_num):
        b = _BlkInfo()
        if _RT.lib.spine_tcm_runtime_mem_info(i, ctypes.byref(b)) != 0:
            continue
        out.append(
            {
                "id": int(b.id),
                "size": int(b.size),
                "affinity": int(b.aff),
                "owner_tid": int(b.owner_tid),
                "acquired": bool(b.is_acquired),
            }
        )
    return out


def held():
    """Ids currently marked acquired."""
    return [b["id"] for b in blocks() if b["acquired"]]


def dead_held(live=None):
    """Acquired ids whose owner thread no longer exists."""
    snap = [b for b in blocks() if b["acquired"]]
    if not snap:
        return []
    if live is None:
        live = live_tids()
    return [b["id"] for b in snap if b["owner_tid"] not in live]


def _force_release(ids):
    freed = []
    for i in ids:
        if _RT.lib.spine_tcm_runtime_mem_force_release(i) == 0:
            freed.append(i)
    return freed


def reap_dead(live=None):
    """Force-release blocks owned by threads that are gone; returns freed ids.

    Safe to call at any time: a block whose owner is alive is never touched,
    so a running kernel cannot lose its TCM under it.  Steady state (nothing
    acquired) costs eight ctypes calls and never walks /proc.
    """
    if not available():
        return []
    global _freed_total
    with _STATE_LOCK:
        ids = dead_held(live)
        if not ids:
            return []
        freed = _force_release(ids)
        if freed:
            _freed_total += len(freed)
            _log(f"reaped {freed}")
        return freed


def release_owned():
    """Force-release blocks owned by this process's own threads.

    Only for exit paths and tests: calling it while a kernel is running in
    one of our threads would pull the TCM out from under it.
    """
    if not available():
        return []
    with _STATE_LOCK:
        own = _own_tids()
        ids = [b["id"] for b in blocks() if b["acquired"] and b["owner_tid"] in own]
        if not ids:
            return []
        freed = _force_release(ids)
        if freed:
            _log(f"released own blocks {freed}")
        return freed


def status():
    """Diagnostics for tests and bug reports."""
    info = {
        "enabled": _enabled(),
        "available": available(),
        "blk_size": 0,
        "blk_num": 0,
        "held": [],
        "dead_held": [],
        "own_held": [],
        "freed_total": _freed_total,
        "reaper": bool(_install_state["thread"] and _install_state["thread"].is_alive()),
        "load_error": _RT.load_error,
    }
    if info["available"]:
        info["blk_size"], info["blk_num"] = layout()
        snap = blocks()
        live = live_tids()
        own = _own_tids()
        info["held"] = [b["id"] for b in snap if b["acquired"]]
        info["dead_held"] = [
            b["id"] for b in snap if b["acquired"] and b["owner_tid"] not in live
        ]
        info["own_held"] = [
            b["id"] for b in snap if b["acquired"] and b["owner_tid"] in own
        ]
    return info


def format_status():
    s = status()
    if not s["enabled"]:
        return "tcm_guard: disabled by env"
    if not s["available"]:
        return f"tcm_guard: unavailable ({s['load_error']})"
    return (
        f"tcm_guard: {s['blk_num']} blocks x {s['blk_size']} B; "
        f"held={s['held']} dead_held={s['dead_held']} own_held={s['own_held']} "
        f"freed_total={s['freed_total']} reaper={s['reaper']}"
    )


def _reaper_loop(stop: threading.Event, wake: threading.Event) -> None:
    me = threading.current_thread()
    while True:
        interval = getattr(me, "tcm_interval", _DEFAULT_INTERVAL)
        if wake.wait(interval):
            wake.clear()
        if stop.is_set():
            return
        try:
            reap_dead()
        except Exception as exc:  # noqa: BLE001 - a reaper must never kill the host
            _log(f"reaper error: {exc!r}")


def _interval() -> float:
    raw = os.environ.get(_ENV_INTERVAL)
    if not raw:
        return _DEFAULT_INTERVAL
    try:
        val = float(raw)
    except ValueError:
        return _DEFAULT_INTERVAL
    return max(0.05, val)


def _install_signal_guard() -> None:
    """Chain SIGABRT/SIGTERM to release our blocks before dying (opt-in)."""
    if os.environ.get(_ENV_SIGNAL, "0") != "1":
        return
    if threading.current_thread() is not threading.main_thread():
        return
    for signum in (signal.SIGABRT, signal.SIGTERM):
        try:
            prev = signal.getsignal(signum)
            if prev is _install_state["signals"].get(signum):
                continue

            def handler(sig, frame, _prev=prev):
                try:
                    release_owned()
                except Exception:  # noqa: BLE001
                    pass
                if callable(_prev):
                    return _prev(sig, frame)
                signal.signal(sig, signal.SIG_DFL)
                os.kill(os.getpid(), sig)

            signal.signal(signum, handler)
            _install_state["signals"][signum] = handler
            _log(f"signal guard installed for {signum}")
        except (ValueError, OSError, RuntimeError) as exc:
            _log(f"signal guard skipped for {signum}: {exc!r}")


def _retune_reaper(interval, thread=None):
    """Apply a new interval to the running reaper and wake it for one tick.

    The interval lives on the Thread object, not in module state, because
    flag_gems imports this backend under two package roots and therefore has
    two instances of this module in one process - the thread is the only
    piece of state both instances share.
    """
    if thread is None:
        thread = _install_state.get("thread")
    if thread is None or not thread.is_alive():
        return False
    thread.tcm_interval = interval
    wake = getattr(thread, "tcm_wake", None)
    if wake is not None:
        wake.set()
    return True


def install(interval=None):
    """Install the guard once per process. Idempotent and never raises."""
    if not _enabled():
        return False
    want = _interval() if interval is None else max(0.05, float(interval))
    if _install_state["installed"]:
        _retune_reaper(want)
        return True
    try:
        if not available():
            return False
        with _STATE_LOCK:
            _install_state["installed"] = True
        # Heal debris from earlier crashes before any kernel compiles.
        freed = reap_dead()
        if freed:
            _log(f"import-time reap freed {freed}")
        atexit.register(release_owned)
        _install_state["atexit"] = release_owned
        # flag_gems imports this backend under two package roots
        # (`_spacemit.tcm_guard` and `flag_gems..._spacemit.tcm_guard`), so
        # there can be two module instances in one process.  One reaper is
        # enough; reuse the thread the other instance started.
        running = [
            t
            for t in threading.enumerate()
            if t.name == _REAPER_NAME and t.is_alive()
        ]
        if running:
            _install_state["thread"] = running[0]
            _retune_reaper(want, running[0])
            _log("reaper already running, reused")
        elif os.environ.get(_ENV_REAPER, "1") != "0":
            stop = threading.Event()
            wake = threading.Event()
            thread = threading.Thread(
                target=_reaper_loop,
                args=(stop, wake),
                name=_REAPER_NAME,
                daemon=True,
            )
            thread.tcm_interval = want
            thread.tcm_wake = wake
            thread.start()
            _install_state["thread"] = thread
            _install_state["stop"] = stop
        _install_signal_guard()
        _log(f"installed: {format_status()}")
        return True
    except Exception as exc:  # noqa: BLE001 - import must never fail on this
        _log(f"install failed: {exc!r}")
        return False


def uninstall() -> None:
    """Stop the reaper thread and drop the atexit hook (tests)."""
    stop = _install_state.get("stop")
    if stop is not None:
        stop.set()
    thread = _install_state.get("thread")
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.0)
    hook = _install_state.get("atexit")
    if hook is not None:
        try:
            atexit.unregister(hook)
        except Exception:  # noqa: BLE001
            pass
    for signum, handler in list(_install_state["signals"].items()):
        try:
            if signal.getsignal(signum) is handler:
                signal.signal(signum, signal.SIG_DFL)
        except (ValueError, OSError, RuntimeError):
            pass
    _install_state.update({"installed": False, "atexit": None, "thread": None,
                           "stop": None, "signals": {}})


def _reset_after_fork() -> None:
    """A forked child inherits locks owned by threads that no longer exist."""
    global _STATE_LOCK
    _STATE_LOCK = threading.RLock()
    _install_state.update({"thread": None, "stop": None})
    _tids_cache = (0.0, frozenset())


if hasattr(os, "register_at_fork"):  # pragma: no branch
    os.register_at_fork(after_in_child=_reset_after_fork)
