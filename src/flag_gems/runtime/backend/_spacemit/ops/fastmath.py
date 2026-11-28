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

"""wave21: shared fast-math primitives for the _spacemit backend.

exp is the most expensive primitive in this backend's reduction/softmax family:
tl.exp lowers to a scalar libm call, measured at ~1.45 ns/element inside the
mid-dim logsumexp kernel (probe183: 1024x256x128 load+sum 12.6 ms versus
load+exp 61.3 ms, i.e. 33.5M exps cost ~48.7 ms).

`exp_fast` computes exp(y) = 2^(y*log2e) as a degree-6 polynomial plus an
integer-bitcast power-of-two scale. Measured 1.15-1.38x faster than tl.exp and
within ~1.5e-5 relative (max abs 1-2e-4 on N(0,2) sums); degree 7 is ~1.3e-6
but loses up to 20% on some row shapes, so degree 6 is the default.

NaN/inf semantics are kept: the small-argument clamp is a comparison plus
select (not fmax), so NaN stays NaN and -inf underflows to 2^-126 ~= 0, the
same way libm exp does. The one difference from libm is that exp(-inf) is
denormal-free (exactly 2^-126 rather than 0), which is below every tolerance
in use.

Kill switch: FLAGGEMS_SPACEMIT_FASTMATH_EXP=0 makes exp_fast call tl.exp.
"""

import os

import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def exp_fast(y, FAST: tl.constexpr):
    """exp(y) with a bitcast-assembled 2^n scale; FAST=0 falls back to libm."""
    if FAST == 0:
        return tl.exp(y)
    yc = y * 1.4426950408889634
    # select, not fmax: -inf -> 2^-126 (~0), NaN stays NaN
    yc = tl.where(yc < -126.0, -126.0, yc)
    n = tl.floor(yc)
    f = yc - n
    p = 1.535336188319500e-4
    p = p * f + 1.339887440266574e-3
    p = p * f + 9.618437357674640e-3
    p = p * f + 5.550332471162809e-2
    p = p * f + 2.402264791363012e-1
    p = p * f + 6.931472028550421e-1
    p = p * f + 1.0
    ni = n.to(tl.int32)
    ni = tl.where(ni > 127, 127, ni)
    scale = ((ni + 127) << 23).to(tl.float32, bitcast=True)
    return p * scale


# wave141: the same exp for a 16-BIT OUTPUT.  f16 has a relative ULP of 4.9e-4
# and bf16 3.9e-3, so the degree-6 fit above (1.5e-5) is far below the rounding
# of the store.  A relative-error least-squares fit of 2^f on [0,1) gives
#   degree 3: max rel 1.36e-4 (0.28 f16 ULP)
#   degree 4: max rel 5.26e-6
# Measured on the smn forward apply (200,2560,24): exp6 12.60 -> exp3 11.71
# ms, and the f16/bf16 output is identical to the degree-6 output after
# rounding on every value probed.  A degree-2 fit (2.7e-3) is 5.6 f16 ULP, too
# coarse.  Keep exp_fast (degree 6) for f32 outputs: degree 3 is 6e-6 relative
# there, i.e. ~50 f32 ULP.
@triton.jit
def exp_fast_lo(y, DEG: tl.constexpr):
    """exp(y) for 16-bit outputs: DEG is 3 (default) or 4."""
    yc = y * 1.4426950408889634
    yc = tl.where(yc < -126.0, -126.0, yc)
    n = tl.floor(yc)
    f = yc - n
    if DEG == 4:
        p = 0.013511553669705061
        p = p * f + 0.051989533466633188
        p = p * f + 0.24150888148396363
        p = p * f + 0.69297425453736616
        p = p * f + 1.0000052589170827
    else:
        p = 0.077823198507192534
        p = p * f + 0.22586804303228206
        p = p * f + 0.6961724023547915
        p = p * f + 0.99986364578457476
    ni = n.to(tl.int32)
    ni = tl.where(ni > 127, 127, ni)
    scale = ((ni + 127) << 23).to(tl.float32, bitcast=True)
    return p * scale


def fastmath_exp_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_FASTMATH_EXP", "1") != "0"


# wave155: exp variant that is exact at 0 -- p = 1 + f*q(f) with f in [0,1).
# The degree-6 fit above is a plain polynomial in f whose constant term is
# 1+1.5e-5, so exp(0) lands 1.5e-5 high; sigmoid(0) then misses 0.5 and
# tanh(0) misses 0 by ~6e-5 (the 1-2r subtraction amplifies it).  Fitting
# q = (2^f - 1)/f instead makes p(0) exactly 1.0 and lowers the error:
#   DEG=3: max relative 7.2e-6 (4 q coeffs, 5 fma total)
#   DEG=4: max relative 2.1e-7 (5 q coeffs) -- accurate enough for f32
# (compare the degree-6 plain fit: 1.5e-5).  Same exponent clamp/bitcast.
@triton.jit
def exp_fast1(y, DEG: tl.constexpr):
    """exp(y) = 2^n * (1 + f*q(f)), exact 1.0 at y == 0."""
    yc = y * 1.4426950408889634
    yc = tl.where(yc < -126.0, -126.0, yc)
    yc = tl.where(yc > 127.0, 127.0, yc)
    n = tl.floor(yc)
    f = yc - n
    if DEG == 4:
        q = 1.789665034e-03
        q = q * f + 9.196802063e-03
        q = q * f + 5.565866421e-02
        q = q * f + 2.402068740e-01
        q = q * f + 6.931475775e-01
    else:
        q = 1.277613213e-02
        q = q * f + 5.342158292e-02
        q = q * f + 2.406542903e-01
        q = q * f + 6.931335957e-01
    p = 1.0 + f * q
    ni = n.to(tl.int32)
    scale = ((ni + 127) << 23).to(tl.float32, bitcast=True)
    return p * scale


def exp_flag() -> int:
    """constexpr FAST argument for exp_fast at launch time."""
    return 1 if fastmath_exp_enabled() else 0

# wave23: reciprocal without the slow scalar division.
# probe205 (1M f32 standalone): 1.0/x 1.60 ns/elem; bit-trick seed + 2 Newton
# 0.51 ns/elem with max relative error 6.7e-6 (3 Newton: 0.55 ns, 1.8e-7).
# The clamp is a select, not fmax, so NaN propagates; exact zero still yields
# +inf (a zero in a negative-order norm poisons the row to 0, as torch does)
# and +inf yields 0 (masked lanes load +inf).
@triton.jit
def recip_fast(x, FAST: tl.constexpr):
    if FAST == 0:
        return 1.0 / x
    xc = tl.where(x < 1.0e-38, 1.0e-38, x)
    r = (0x7EF311C3 - xc.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    r = r * (2.0 - xc * r)
    r = r * (2.0 - xc * r)
    r = tl.where(x == 0.0, float("inf"), r)
    r = tl.where(x == float("inf"), 0.0, r)
    return r


def fastmath_recip_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_FASTMATH_RECIP", "1") != "0"


def recip_flag() -> int:
    """constexpr FAST argument for recip_fast at launch time."""
    return 1 if fastmath_recip_enabled() else 0
