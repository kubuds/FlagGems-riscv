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

import importlib.util
import os
from typing import Any

import torch

from backend_utils import VendorDescriptor  # noqa: E402

# wave172: the spine-torch build on this board carries a oneDNN convolution
# path that never returns for batch >= 2 (2x3x8x8 did not finish in 40 s, with
# 16 threads or 1) and is pathologically slow even at batch 1 (a 1x64x32x32
# f32 conv did not finish in 100 s).  The im2col+gemm fallback is numerically
# correct (identical to the batch-1 slices, 4e-6 against the gems kernel) and
# finishes the same conv in tens of ms, so the backend turns oneDNN off unless
# FLAGGEMS_SPACEMIT_MKLDNN=1 asks to keep it.
_mkldnn = getattr(torch.backends, "mkldnn", None)
if _mkldnn is not None and os.environ.get("FLAGGEMS_SPACEMIT_MKLDNN", "0") != "1":
    _mkldnn.enabled = False

if importlib.util.find_spec("triton.backends.spine_triton") is not None:
    from .utils.config_pre_hook import setup_triton_config

    setup_triton_config()

    from .malloc_tune import apply_malloc_tune

    apply_malloc_tune()

    import triton  # noqa: E402
    from triton.backends.spine_triton.driver import CPUDriver  # noqa: E402

    triton.runtime.driver.set_active(CPUDriver())  # noqa: E402

    # wave173: the TCM pool (8 x 384 KB) is shared by every process on the
    # card and each compiled kernel is bound to one tcm_id, so a process that
    # died without unwinding leaves a block acquired forever and every later
    # kernel compiled for that id aborts with `spineTcmAcquire failed`.  The
    # guard reaps dead-owner blocks now and every 30 s, and releases our own
    # blocks at exit; it fails open and is disabled by
    # FLAGGEMS_SPACEMIT_TCM_GUARD=0.
    try:
        from . import tcm_guard

        tcm_guard.install()
    except Exception:  # noqa: BLE001 - never break backend import
        pass


vendor_info = VendorDescriptor(
    vendor_name="spacemit",
    device_name="cpu",
    device_query_cmd="spacemit-tcm-smi",
    fp64_enabled=False,
    bf16_enabled=False,
    int64_enabled=False,
)


class _DeviceGuard:
    def __init__(self, index: int):
        self.idx = index
        self.prev_idx = -1

    def __enter__(self):
        self.prev_idx = self.idx

    def __exit__(self, type: Any, value: Any, traceback: Any):
        self.idx = self.prev_idx
        return False


class _DeviceWrapper:
    def __init__(self, device: Any): ...

    def __enter__(self): ...

    def __exit__(self, type: Any, value: Any, traceback: Any):
        ...
        return False

    @staticmethod
    def current_device():
        """Return device index for kernel cache. CPU backend always uses device 0."""
        return 0


CUSTOMIZED_UNUSED_OPS = ()


__all__ = ["*"]
