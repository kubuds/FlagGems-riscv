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


# wave156: erf and tanh for the activation family (erf/gelu/silu context).
#
# erf has no cheap libm alternative here: the generic kernel lowers to a scalar
# erff call and measures 0.58 GB/s (f16 115.7 ms) / 1.32 GB/s (f32 101.9 ms) at
# 16.8M elements.  Abramowitz-Stegun 7.1.26
#   erf(|x|) = 1 - (a1 t + a2 t^2 + ... + a5 t^5) * exp(-x^2),
#   t = 1 / (1 + 0.3275911 |x|)
# has max absolute error 1.5e-7 in exact arithmetic.  t comes from the wave23
# bit-seed + 3 Newton (1.8e-7) instead of a scalar divide; exp(-x^2) is
# exp_fast1 deg4 (2.1e-7).  Total measured error is ~3e-7 absolute, i.e. the
# f32 atol 1e-4 has 300x headroom and f16 rounds to <=1 ulp.  Properties kept:
# x == 0 returns x (both signed zeros), |x| = inf clamps t to 0 through the
# d-clamp and returns +-1, NaN propagates, x*x overflow is harmless (the
# exponent clamp pins exp to 2^-126 and the poly term underflows).
@triton.jit
def erfc_abs(x):
    """erfc(|x|) = poly(t) * exp(-x^2), A&S 7.1.26; ~2e-7 relative."""
    ax = tl.abs(x)
    d = 1.0 + 0.3275911 * ax
    # d >= 2^127 would make the bit-seed negative; the clamp also turns
    # d == inf into a finite 1e38 (NaN stays NaN: NaN > 1e38 is false)
    d = tl.where(d > 1.0e38, 1.0e38, d)
    t = (0x7EF311C3 - d.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    # residual Newton r <- r - r*(d*r - 1): the textbook r*(2-d*r) stalls one
    # f32 ulp below 1.0 for d == 1 (probe w156/5: r3 == 0.99999994 forever)
    # because the 2-d*r subtraction rounds at ~6e-8 absolute; the residual form
    # reaches exactly 1.0 (and exactly 0.5 for d == 2).
    t = t - t * (d * t - 1.0)
    t = t - t * (d * t - 1.0)
    t = t - t * (d * t - 1.0)
    p = 1.061405429
    p = p * t + -1.453152027
    p = p * t + 1.421413741
    p = p * t + -0.284496736
    p = p * t + 0.254829592
    e = exp_fast1(-(ax * ax), 4)
    q = p * t * e
    # erfc underflows f32 at |x| > ~10 (erfc(10) = 2.1e-45); exp_fast1's floor
    # of 2^-126 would leave a ~1e-42 residue there, which gelu then multiplies
    # by 0.5*x and reports as -6e-39 instead of -0.0
    return tl.where(ax > 10.0, 0.0, q)


@triton.jit
def erf_fast(x):
    """erf(x), A&S 7.1.26 with a bit-seed reciprocal; ~3e-7 absolute."""
    q = erfc_abs(x)
    r = tl.where(x < 0.0, q - 1.0, 1.0 - q)
    # |x| < 1e-3: erf(x) = 2/sqrt(pi) * x (the x^3/3 term is 3e-10 relative),
    # which keeps the tiny-x values exact instead of 1 - (1 - 1e-9)
    r = tl.where(tl.abs(x) < 1.0e-3, 1.1283791670955126 * x, r)
    return r


# wave156: tanh as exp_fast1 + 3-Newton reciprocal (same formula and guards as
# the wave155 tanh_kernel_poly in tanh.py; kept here so gelu's tanh mode and
# tanh itself share one implementation).  The |x| < 1e-3 identity branch is
# what keeps tanh(0) exact: the reciprocal lands one f32 ulp below 0.5 and
# 1 - 2r would otherwise return 6e-8 instead of 0.
@triton.jit
def tanh_fast(x):
    """tanh(x) = 1 - 2/(exp(2x)+1); exact 0 at 0, +-1 at +-inf."""
    e = exp_fast1(2.0 * x, 4)
    d = 1.0 + e
    d = tl.where(d < 1.0e-38, 1.0e-38, d)
    d = tl.where(d > 1.0e38, 1.0e38, d)
    r = (0x7EF311C3 - d.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    r = r - r * (d * r - 1.0)
    r = r - r * (d * r - 1.0)
    r = r - r * (d * r - 1.0)
    y = 1.0 - 2.0 * r
    y = tl.where(x == float("inf"), 1.0, y)
    # |x| >= 9: tanh is within one f32 ulp of 1 and 1 + y = 2 eps would be
    # amplified by 0.5*x in gelu (~6e-4 at x = 1e4); saturate like torch does.
    y = tl.where(tl.abs(x) >= 9.0, tl.where(x < 0.0, -1.0, 1.0), y)
    y = tl.where(tl.abs(x) < 1.0e-3, x, y)
    return y
