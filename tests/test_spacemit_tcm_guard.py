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
"""The in-process TCM guard heals leaked blocks (wave173).

The K3 TCM pool (8 blocks x 384 KB) is shared by the whole card and every
compiled kernel is bound to one ``tcm_id``.  A process that dies without
unwinding leaves its block acquired forever, so every later kernel compiled
for that id aborts with ``spineTcmAcquire failed``.  ``tcm_guard`` reaps
blocks whose owning thread is gone, releases our own blocks at exit and keeps
a slow reaper thread for long-lived processes.

These tests cover the three behaviours that matter: an orphaned block is
freed, a block owned by a live thread is never touched, and the reaper thread
heals the pool without anyone calling ``reap_dead`` by hand.
"""

import ctypes
import os
import subprocess
import sys
import threading
import time

import pytest

import flag_gems  # noqa: F401
from flag_gems.runtime.backend._spacemit import tcm_guard

LIB = "libspine_tcm.so.3"


class _MemInfo(ctypes.Structure):
    _fields_ = [("blk_size", ctypes.c_size_t), ("blk_num", ctypes.c_size_t),
                ("is_fake_tcm", ctypes.c_int)]


class _BlkInfo(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("va", ctypes.c_void_p),
                ("size", ctypes.c_size_t), ("phys", ctypes.c_uint64),
                ("aff", ctypes.c_uint64), ("owner_tid", ctypes.c_int),
                ("is_acquired", ctypes.c_int)]


def _lib():
    lib = ctypes.CDLL(LIB)
    lib.spine_tcm_runtime_mem_try_wait.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.spine_tcm_runtime_mem_try_wait.restype = ctypes.c_int
    lib.spine_tcm_runtime_mem_info.argtypes = [ctypes.c_int, ctypes.POINTER(_BlkInfo)]
    lib.spine_tcm_runtime_mem_info.restype = ctypes.c_int
    lib.spine_tcm_runtime_mem_force_release.argtypes = [ctypes.c_int]
    lib.spine_tcm_runtime_mem_force_release.restype = ctypes.c_int
    return lib


def _acquire(blk, timeout=100):
    # Returns whatever the runtime returns; the first call on a fresh thread
    # returns an uninitialised value even on success, so callers check state.
    return _lib().spine_tcm_runtime_mem_try_wait(blk, timeout)


def _force(blk):
    try:
        _lib().spine_tcm_runtime_mem_force_release(blk)
    except OSError:
        pass


def _free_id(guard):
    taken = set(guard.held())
    for i in range(guard.layout()[1]):
        if i not in taken:
            return i
    pytest.skip("all TCM blocks are held, cannot stage a leak")


@pytest.fixture
def guard():
    if not os.path.exists(f"/dev/tcm_sync_mem") and not tcm_guard.available():
        pytest.skip("K3 TCM runtime not available")
    if not tcm_guard.available():
        pytest.skip("K3 TCM runtime not available")
    return tcm_guard


def test_layout(guard):
    size, num = guard.layout()
    assert num >= 1
    assert size % 4096 == 0
    assert size >= 64 * 1024


def test_status_shape(guard):
    s = guard.status()
    for key in ("enabled", "available", "blk_num", "held", "dead_held",
                "own_held", "reaper", "freed_total"):
        assert key in s
    assert guard.format_status().startswith("tcm_guard:")


def test_reap_dead_frees_orphan(guard):
    blk = _free_id(guard)
    pid = os.fork()
    if pid == 0:  # pragma: no cover - child
        _acquire(blk)
        os._exit(0)
    os.waitpid(pid, 0)
    try:
        deadline = time.time() + 3
        while time.time() < deadline:
            if blk in guard.dead_held(live=guard.live_tids(0)):
                break
            time.sleep(0.02)
        assert blk in guard.held(), "child did not acquire the block"
        assert blk in guard.dead_held(live=guard.live_tids(0))
        freed = guard.reap_dead(live=guard.live_tids(0))
        assert blk in freed
        assert blk not in guard.held()
    finally:
        _force(blk)


def test_reap_keeps_live_owner(guard):
    blk = _free_id(guard)
    ready = threading.Event()
    done = threading.Event()

    def worker():
        _acquire(blk, 1000)
        ready.set()
        done.wait(10)

    t = threading.Thread(target=worker, name="tcm-holder")
    t.start()
    try:
        assert ready.wait(10)
        assert blk in guard.held()
        freed = guard.reap_dead(live=guard.live_tids(0))
        assert blk not in freed, "reaper stole a block from a live thread"
        assert blk in guard.held()
    finally:
        done.set()
        t.join(10)
        _force(blk)


def test_release_owned_frees_our_block(guard):
    blk = _free_id(guard)
    try:
        _acquire(blk)
        assert blk in guard.held()
        assert blk in guard.status()["own_held"]
        freed = guard.release_owned()
        assert blk in freed
        assert blk not in guard.held()
    finally:
        _force(blk)


def test_reaper_thread_heals(guard):
    # The reaper interval lives on the shared thread object, so install()
    # retunes a reaper that another copy of this module started.
    os.environ["FLAGGEMS_SPACEMIT_TCM_REAPER_INTERVAL"] = "0.1"
    blk = None
    try:
        assert guard.install()
        assert guard.status()["reaper"]
        blk = _free_id(guard)
        pid = os.fork()
        if pid == 0:  # pragma: no cover - child
            _acquire(blk)
            os._exit(0)
        os.waitpid(pid, 0)
        deadline = time.time() + 8
        while time.time() < deadline:
            if blk not in guard.held():
                break
            time.sleep(0.05)
        assert blk not in guard.held(), "reaper thread did not heal the orphan"
    finally:
        os.environ.pop("FLAGGEMS_SPACEMIT_TCM_REAPER_INTERVAL", None)
        guard.install()
        if blk is not None:
            _force(blk)


def test_install_is_idempotent(guard):
    assert guard.install()
    first = guard.status()["reaper"]
    assert guard.install()
    assert guard.status()["reaper"] == first


def test_disabled_by_env():
    code = (
        "from flag_gems.runtime.backend._spacemit import tcm_guard as g;"
        "print(g.install(), g.available(), g.status()['enabled'],"
        " g.format_status())"
    )
    env = dict(os.environ)
    env["FLAGGEMS_SPACEMIT_TCM_GUARD"] = "0"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    fields = out.stdout.strip().split()
    assert fields[0] == "False"
    assert fields[1] == "False"
    assert fields[2] == "False"
    assert "disabled by env" in out.stdout
