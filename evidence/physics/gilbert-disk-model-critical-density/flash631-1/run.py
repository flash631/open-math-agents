# SPDX-License-Identifier: Apache-2.0
r"""Certified bounds for the planar Gilbert disk model (connection distance 1).

The lower verifier modifies TataSatyaPratheek's Left to Solve contribution
#292853 under the Apache License, Version 2.0. Changes include a split lens
kernel, subcell averaging, sharper chord tests and sparse angular sums.
The upper verifier uses signed triangular-tile exploration. It draws on
the ideas in contributions #241947, #308237 and #284633.
The accompanying README gives the proofs and directed arithmetic.
"""

import gc
import json
import os
import sys
import time
from fractions import Fraction
from bisect import bisect_left
from math import factorial, isqrt

for _env in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env] = "1"
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions must be enabled.")
if np.dtype(int).itemsize != 8:
    raise RuntimeError("64-bit NumPy integer environment required.")

T0 = time.monotonic()


def log(*args):
    print(f"{time.monotonic() - T0:6.2f}s", *args, file=sys.stderr, flush=True)


MODULI_AND_ROOTS = ((592897, 153626), (600577, 191212), (606721, 91336))


def reduce_residue(x, p):
    """Reduce an exact binary64 integer array to signed residues, in place."""
    # |x| <= 2**52 throughout. Reciprocal and product rounding have total
    # error below (2**52 / p) * 2**-51 < 1/2, so |round(x/p) - x/p| < 1.
    # The integer multiple removed has magnitude <= 2**52 + p < 2**53.
    nearest = x * (1.0 / p)
    np.rint(nearest, out=nearest)
    nearest *= p
    x -= nearest
    return x


def angular_bases(L, out_count, *, modes=None, modulus_and_root=None):
    """Return the forward kernel, forward histogram, and inverse matrices."""
    assert (modes is None) != (modulus_and_root is None)
    i = np.arange(L + 1, dtype=np.int64)[:, None]
    t = np.arange(L // 2, dtype=np.int64)[:, None]
    m = np.arange(out_count, dtype=np.int64)[None, :]
    if modulus_and_root is None:
        h = np.arange(modes, dtype=np.int64)[None, :]
        k_base = 2 * np.cos((np.pi / L) * (i * h))
        k_base[[0, L]] *= 0.5
        h_base = 2 * np.cos((np.pi / L) * ((t + 0.5) * h))
        inv_base = np.cos((np.pi / L) * (h.T * (m + 0.5))) / L
        inv_base[0] *= 0.5
        return tuple(x.astype(np.float32) for x in (k_base, h_base, inv_base))

    p, root = modulus_and_root
    period = 2 * L
    assert p % 2 == 1 and all(p % trial for trial in range(3, isqrt(p) + 1, 2))
    assert (p - 1) % period == 0 and pow(root, L, p) == p - 1
    assert (L & (L - 1)) == 0
    pw = np.array([pow(root, j, p) for j in range(period)], dtype=np.int64)
    h = np.arange(L, dtype=np.int64)[None, :]
    k_base = pw[(i * h) % period] + pw[(-i * h) % period]
    k_base[[0, L]] = pw[(i[[0, L]] * h) % period]
    h_base = pw[(t * h) % period] + pw[(-h * (t + 1)) % period]
    inv_base = pw[(-h.T * m) % period] + pw[(h.T * (m + 1)) % period]
    inv_base[0] = 1
    inv_base = inv_base * pow(period, -1, p)
    return tuple((x % p).astype(np.float64) for x in (k_base, h_base, inv_base))


def kernel_spectrum(weights, basis):
    """Group frequency first for the batched matrix multiplication."""
    return np.ascontiguousarray((weights.astype(basis.dtype) @ basis).transpose(2, 0, 1))


def angular_sum(kernel, hist, b_count, blocks, bases, *, p=None, cached_kernel=None):
    """Sum products over kernel rows using only occupied histogram slots."""
    forward_k, forward_h, inverse = bases
    freq_count = forward_k.shape[1]
    dtype = forward_k.dtype
    y_hat = np.zeros((freq_count, kernel.shape[0], b_count), dtype=dtype)
    for block_index, (k0, k1, local_k, live_b, local_b, src, local_slot) in enumerate(blocks):
        if p is not None:
            inner_size = max(forward_k.shape[0], forward_h.shape[0], k1 - k0, freq_count)
            assert inner_size * (p - 1)**2 + p <= 2**52
        if cached_kernel is None:
            left = kernel_spectrum(kernel[:, k0:k1, :], forward_k)
        else:
            left = cached_kernel[block_index]
        h_src = np.zeros((len(local_k), forward_h.shape[0]), dtype=dtype)
        h_src.ravel()[local_slot] = hist[src]
        if p is not None:
            reduce_residue(left, p)
            reduce_residue(h_src, p)
        h_hat = h_src @ forward_h
        if p is not None:
            reduce_residue(h_hat, p)
        right = np.zeros((freq_count, k1 - k0, len(live_b)), dtype=dtype)
        right[:, local_k, local_b] = h_hat.T
        del h_src, h_hat
        total = left @ right
        del right, left
        total += y_hat[:, :, live_b]
        if p is not None:
            reduce_residue(total, p)
        y_hat[:, :, live_b] = total
    result = np.ascontiguousarray((y_hat.transpose(1, 2, 0) @ inverse).transpose(0, 2, 1))
    if p is not None:
        return reduce_residue(result, p).astype(np.int64) % p
    return result


def lower_bound():
    LAM, DEN = 9142, 10000
    S_bins, D_bins, fine_subdiv = 48, 4, 4
    # Divisibility-aligned grid parameters
    F, L, N, M = 128, 256, 384, 1024
    RB = 2 * N       # 768 = 2 * N = 6 * F = 32 * J
    U = 640          # radial integration bins in regular kernel
    J = 24           # u = |P - B| chord distance buckets
    R_H = 64         # r, d bins in 4D B-not-in-D_P tax
    NU = 96          # s bins in 4D tax (N // NU = 4)
    NA = 64          # angular half-quadrant bins in 4D tax
    NQ = 16          # q = |C - P| bins on [1, 2]
    NAP = 16         # |alpha_P| bins on [0, 3*pi/4]
    N_SP = 32        # s' bins in 4D tax
    N_DEL = 64       # |phi - gamma| bins on [0, pi]
    N_GAM = 64       # gamma bins on [0, pi/2]
    LCM = 384        # common denominator for tax grids

    D = 12000
    STEP_H = 40      # coarse weight levels in 4D tax: D_H = 300
    D_H = D // STEP_H
    K = 8000
    K_REG_MAX = 4 * K
    RF = 16 * N      # fine lens distance grid
    FINE_E = 50000   # fine exponential factors fit in uint16
    T = 65536
    S = 10**9
    P0, P1 = 3141592653, 3141592654
    G, E = 100000, 1000000
    E_H = 1000

    L_ACT = (2 * L + 2) // 3 + 1  # 172 (covers [0, 2*pi/3])
    M_PER_L = M // L              # 4
    M_ACT = L_ACT * M_PER_L       # 688

    # Exact integer contraction denominator: Z0 <= 2 * N^2 * M * K / (lambda * pi)
    Z0 = 2 * N * N * M * K * DEN * S // (LAM * P1)

    # Verify all divisibility and 64-bit integer overflow invariants upfront
    assert N % F == 0 and M % L == 0 and T % (2 * L) == 0 and (L & (L - 1)) == 0
    assert RB % F == 0 and RB % N == 0 and RB % J == 0 and RB % D_bins == 0
    assert R_H % D_bins == 0 and N % NU == 0 and (T // 2) % NA == 0 and (3 * T // 4) % NAP == 0
    assert T % N_DEL == 0 and (T // 2) % N_GAM == 0 and D % STEP_H == 0
    assert LCM % R_H == 0 and LCM % NU == 0 and LCM % F == 0 and LCM % N == 0
    assert LCM % NQ == 0 and LCM % J == 0 and LCM % N_SP == 0
    assert 0 < LAM <= DEN and 0 < S_bins <= N
    assert fine_subdiv in (2, 4) and RF % (fine_subdiv * N) == 0 and T % (fine_subdiv * M) == 0
    assert 0 < K_REG_MAX <= 65535 and 0 < FINE_E <= 65535
    assert 9 * RF * RF * (S + 12) < 2**63
    assert 9 * RF * RF * (S // 1000) < 2**63
    assert RB * (S + 12) * E < 2**63
    assert 2 * N * N * M * D * K_REG_MAX < 2**63
    assert D * FINE_E + FINE_E < 2**63
    assert (fine_subdiv**3) * (2 * N - 1) * FINE_E < 2**63
    assert D * Z0 < 2**63
    assert 4 * RB * RB * U * U * (S // 1000) < 2**63
    assert 9 * RB * RB * (S + 12) < 2**63
    assert 9 * RB**3 * (S + 12) < 2**63
    assert J * J * (S * RB * RB + 1) < 2**63
    assert 6 * T * U * U * (G * LAM * P1 // (DEN * S) + 1) < 2**63
    assert 9 * S * LCM * LCM < 2**63
    assert 2 * LCM * (S + 12) * E < 2**63
    assert 2 * T * R_H * (4 * R_H) * (D * E_H) < 2**63
    assert S * DEN % G == 0
    assert L // 2 < 256

    def ix(n):
        return np.arange(n, dtype=np.int64)

    def ceildiv(x, den):
        return -((-x) // den)

    # --- 1. Exact integer scalar tables (cosine, arccos, arctan, exp) ---
    def cosine(i, d):
        """Approximate S * cos(pi * i / d) for i in [0, d]. Proven error <= 12."""
        x = P0 * np.minimum(i, d - i) // d
        y = S
        for j in range(20, 0, -2):
            y = S - (y * x // (S * j)) * x // (S * (j - 1))
        return np.where(2 * i <= d, y, -y)

    COS = cosine(ix(T + 1), T)
    LO = np.minimum.accumulate(COS - 12)
    HI = np.maximum.accumulate((COS + 12)[::-1])[::-1]
    assert LO[0] <= S and HI[0] >= S and LO[T // 2] <= 0 <= HI[T // 2]

    def arclo(num, den):
        """Exact lower bound (in pi/T units) on arccos(clip(num/den, -1, 1)) for den > 0."""
        val = ceildiv(num * (S // 1000), den) * 1000
        j = np.searchsorted(-LO, -val, side="right") - 1
        return np.where(num <= -den, T, np.maximum(0, j))

    def archi(num, den):
        """Exact upper bound (in pi/T units) on arccos(clip(num/den, -1, 1)) for den > 0."""
        return T - arclo(-num, den)

    def cap_hi(d, r_lo, r_hi, disk_radius):
        """Upper angular half-width over a radial interval at fixed d >= disk_radius."""
        c = d * d - disk_radius * disk_radius

        def at_radius(r):
            return archi(c + r * r, np.maximum(1, 2 * d * r))

        endpoints = np.maximum(at_radius(r_lo), at_radius(r_hi))
        critical = (r_lo * r_lo <= c) & (c <= r_hi * r_hi)
        critical_hi = T // 2 - arclo(disk_radius, d)
        return np.where(critical, np.maximum(endpoints, critical_hi), endpoints)

    tj = ix(T // 2)
    sin_lo_t = np.maximum(0, LO[T // 2 - tj])
    sin_hi_t = np.maximum(0, HI[T // 2 - tj])
    cos_lo_t = LO[tj]
    cos_hi_t = np.maximum(1, HI[tj])
    TAN_LO = np.maximum.accumulate(sin_lo_t * E // cos_hi_t)
    TAN_HI = np.maximum.accumulate(
        np.where(cos_lo_t > 0, ceildiv(sin_hi_t * E, np.maximum(1, cos_lo_t)), 10**15)
    )
    assert TAN_LO[0] == 0 and TAN_LO[-1] > 10**9

    def atan_lo(num, den):
        """Exact lower bound (in pi/T units) on arctan(num / den) for num >= 0, den > 0."""
        val = (num * E) // den
        return np.maximum(0, np.searchsorted(TAN_HI, val, side="right") - 1)

    def atan_hi(num, den):
        """Exact upper bound (in pi/T units) on arctan(num / den) for num >= 0, den > 0."""
        val = ceildiv(num * E, den)
        return np.minimum(T // 2, np.searchsorted(TAN_LO, val, side="left"))

    def exp_tables():
        """Exact lower/upper bounds on E * exp(-i / G) for i in [0, 2*G]."""
        ts = ix(2 * G + 1)
        scale = 10**11
        y = np.full(2 * G + 1, scale, dtype=np.int64)
        for j in range(20, 0, -1):
            y = scale - (y * ts) // (j * G)
        exp_hi = np.maximum.accumulate(ceildiv(y + 12, scale // E)[::-1])[::-1]
        exp_lo = np.minimum.accumulate(np.maximum(0, (y - 12) // (scale // E)))
        assert exp_lo[0] <= E <= exp_hi[0] and np.all(exp_lo <= exp_hi)
        return exp_lo, exp_hi

    EXP_LO, EXP_HI = exp_tables()

    def lens_1_s_upper_G(d_num, s_num, den):
        """Certified upper bound on G * lam * |D_1 cap B(d/den, s/den)| for d >= den >= s > 0."""
        d = np.asarray(d_num, dtype=np.int64)
        s = np.asarray(s_num, dtype=np.int64)
        nonempty = d < den + s
        n1 = d * d + den * den - s * s
        d1 = 2 * d * den
        t1_lo = arclo(n1, d1)
        t1_hi = archi(n1, d1)
        n2 = d * d + s * s - den * den
        d2 = np.maximum(1, 2 * d * s)
        t2_hi = archi(n2, d2)
        sin1_lo = np.minimum(
            np.maximum(0, LO[np.abs(T // 2 - t1_lo)]),
            np.maximum(0, LO[np.abs(T // 2 - t1_hi)]),
        )
        term1 = ceildiv(P1 * t1_hi, T) * (den * den)
        term2 = ceildiv(P1 * t2_hi, T) * (s * s)
        term3 = d * den * sin1_lo
        area_scaled = np.maximum(0, term1 + term2 - term3)
        area_S = ceildiv(area_scaled, den * den)
        res = ceildiv(area_S * LAM, (S * DEN) // G)
        return np.where(nonempty, res, 0)

    def fine_lens_factors():
        """Upper bounds on exp(-lambda * unit/radius-s lens), scaled by FINE_E."""
        d = RF + ix(RF + 1)[None, :]
        n_radii = fine_subdiv * N
        factors = np.full((n_radii, RF + 1), FINE_E, dtype=np.uint16)
        for i0 in range(1, n_radii, 16):
            i1 = min(n_radii, i0 + 16)
            s = (ix(i1 - i0) + i0)[:, None] * (RF // n_radii)
            t1_lo = arclo(d * d + RF * RF - s * s, 2 * d * RF)
            t1_hi = archi(d * d + RF * RF - s * s, 2 * d * RF)
            t2_lo = arclo(d * d + s * s - RF * RF, 2 * d * s)
            sin1_hi = HI[T // 2 - np.minimum(T // 2, t1_hi)]
            term1 = (P0 * t1_lo // T) * (RF * RF)
            term2 = (P0 * t2_lo // T) * (s * s)
            term3 = d * RF * sin1_hi
            area_S = np.maximum(0, term1 + term2 - term3) // (RF * RF)
            x = np.where(d < RF + s, area_S * LAM // ((S * DEN) // G), 0)
            assert int(x.min()) >= 0 and int(x.max()) <= 2 * G
            factors[i0:i1] = np.minimum(FINE_E, ceildiv(FINE_E * EXP_HI[x], E))
        return factors

    # --- 2. Non-uniform s cuts and the adaptive grid for the outer center C_+ ---
    def make_s_cuts():
        raw = [0]
        for k in range(1, S_bins):
            c = (3 * (N * k // S_bins) + 7 * isqrt(N * N * k // S_bins) + 5) // 10
            c = max(raw[-1] + 1, min(N - (S_bins - k), c))
            raw.append(c)
        raw.append(N)
        return raw

    s_cuts = make_s_cuts()
    s_cuts_arr = np.array(s_cuts[:-1], dtype=np.int64)
    s_upper_rb = np.array([2 * c for c in s_cuts[1:]], dtype=np.int64)
    ds_rb = np.array([2 * (s_cuts[k + 1] - s_cuts[k]) for k in range(S_bins)], dtype=np.int64)
    ds_max_rb = int(ds_rb.max())

    eta_f = Fraction(1, 2 * N)
    pi_hi = Fraction(P1, S)
    tau_f = pi_hi / (2 * M)
    e_c_f = eta_f + tau_f + tau_f * tau_f / 2 + Fraction(20, S) + Fraction(1, 2 * N * S)
    x_max_f = e_c_f / Fraction(4, 5)
    assert x_max_f < Fraction(1, 100)
    DELTA_NUM_F = e_c_f * (1 + x_max_f * x_max_f)
    DELTA_CONST = int(DELTA_NUM_F * RB * S * T // P0) + 1
    R_SHIFT_RB = int(ceildiv((Fraction(1, N) + pi_hi / M + Fraction(100, S)) * RB, 1))
    assert R_SHIFT_RB == 5

    def build_r_grids():
        flat_cuts = list(range(RB, 1230, 12)) + list(range(1230, 2 * RB + 1, 18))
        if flat_cuts[-1] != 2 * RB:
            flat_cuts.append(2 * RB)
        flat_cuts = np.array(flat_cuts, dtype=np.int64)

        row_meta = []
        for j in range(len(flat_cuts) - 1):
            row_meta.append((-1, int(flat_cuts[j]), min(2 * RB, int(flat_cuts[j + 1]) + R_SHIFT_RB), ds_max_rb))

        per_s = []
        for sk in range(S_bins):
            s_upper = int(s_upper_rb[sk])
            r_top = RB + s_upper
            cuts = [RB]
            if s_upper >= (65 * RB) // 100:
                st1, st2, st3 = 3, 6, 12
            elif s_upper >= (35 * RB) // 100:
                st1, st2, st3 = 5, 8, 14
            else:
                st1, st2, st3 = 8, 12, 18
            cur = RB + st1
            while cur < r_top:
                cuts.append(cur)
                if cur < (130 * RB) // 100:
                    cur += st1
                elif cur < (160 * RB) // 100:
                    cur += st2
                else:
                    cur += st3
            cuts.append(r_top)
            arr = np.array(cuts, dtype=np.int64)
            start_idx = len(row_meta)
            for j in range(len(arr) - 1):
                rhi = min(2 * RB, int(arr[j + 1]) + R_SHIFT_RB)
                row_meta.append((sk, int(arr[j]), rhi, int(ds_rb[sk])))
            per_s.append((start_idx, arr))
        return flat_cuts, per_s, row_meta

    flat_cuts, per_s_raw, row_meta_raw = build_r_grids()
    N_K = len(row_meta_raw)
    assert N_K < 32767
    n_flat = len(flat_cuts) - 1

    sort_keys = []
    for k_old, (sk, rlo, _, _) in enumerate(row_meta_raw):
        key = rlo - (int(s_upper_rb[sk]) if sk >= 0 else RB)
        sort_keys.append((key, sk, rlo, k_old))
    sort_keys.sort()
    old_to_new = np.empty(N_K, dtype=np.int32)
    row_meta = []
    for k_new, (_, _, _, k_old) in enumerate(sort_keys):
        old_to_new[k_old] = k_new
        row_meta.append(row_meta_raw[k_old])

    r_lo_all = np.array([m[1] for m in row_meta], dtype=np.int64)
    r_hi_all = np.array([m[2] for m in row_meta], dtype=np.int64)
    ds_all = np.array([m[3] for m in row_meta], dtype=np.int64)
    sk_all = np.array([m[0] for m in row_meta], dtype=np.int64)

    assert int(r_lo_all.min()) >= RB
    delta_all = ceildiv(DELTA_CONST, r_lo_all) + 1
    step = T // L  # 256

    ds_lvls = sorted(set(min(ds_max_rb, v) for v in (14, 18, 22, 26, 34, 46, ds_max_rb)))
    ch_keys = []
    ch_s_groups = {}
    for k in range(N_K):
        rlo_q = (int(r_lo_all[k]) // 6) * 6
        rhi_q = int(ceildiv(int(r_hi_all[k]), 6)) * 6
        ds_q = next(v for v in ds_lvls if int(ds_all[k]) <= v)
        sk = int(sk_all[k])
        key = (rlo_q, rhi_q, ds_q, sk >= 0)
        ch_keys.append(key)
        ch_s_groups.setdefault(key, set()).add(sk)
    ch_keys_sorted = sorted(ch_s_groups)
    ch_key_to_id = {key: i for i, key in enumerate(ch_keys_sorted)}
    ch_meta = []
    for key in ch_keys_sorted:
        rlo_q, rhi_q, ds_q, active = key
        s_peak = 0
        mix = Fraction(0)
        neg = 0
        if active:
            pairs = [(int(s_upper_rb[sk]), int(ds_rb[sk])) for sk in ch_s_groups[key]]
            s_peak = max(upper for upper, ds in pairs)
            mix = max(Fraction(ds, upper) for upper, ds in pairs)
            neg = min(ds * (upper - ds) for upper, ds in pairs)
        ch_meta.append((rlo_q, rhi_q, int(ceildiv(DELTA_CONST, rlo_q)) + 1, ds_q, s_peak, mix.numerator, mix.denominator, neg))
    ch_id_of_k = np.array([ch_key_to_id[key] for key in ch_keys], dtype=np.int32)
    N_CH_RAW = len(ch_meta)

    # --- 3. Exact integer chord table ch_bin_tbl (F, N_CH, L+1) with dead-row pruning ---
    ch_rlo = np.array([c[0] for c in ch_meta], dtype=np.int64)
    ch_rhi = np.array([c[1] for c in ch_meta], dtype=np.int64)
    ch_del = np.array([c[2] for c in ch_meta], dtype=np.int64)
    ch_ds = np.array([c[3] for c in ch_meta], dtype=np.int64)
    ch_s_peak = np.array([c[4] for c in ch_meta], dtype=np.int64)
    ch_mix_num = np.array([c[5] for c in ch_meta], dtype=np.int64)
    ch_mix_den = np.array([c[6] for c in ch_meta], dtype=np.int64)
    ch_neg = np.array([c[7] for c in ch_meta], dtype=np.int64)

    lo_ang_ch = np.maximum(0, (ix(L + 1)[None, :] - 1) * step - ch_del[:, None])
    ca_ch = HI[lo_ang_ch]
    phi_hi_ch = T // 2 - arclo(ch_s_peak, ch_rlo)
    alpha_lo_ch = np.maximum(0, lo_ang_ch - phi_hi_ch[:, None])
    ca_ab = HI[alpha_lo_ch]

    u_lim_num = (ix(J)[None, :] + 1) * RB - J * ch_ds[:, None]
    ch_cuts = np.where(u_lim_num > 0, S * np.maximum(0, u_lim_num) ** 2, -1)
    ch_direct_cuts = S * ((ix(J) + 1) * RB) ** 2
    a_step_rb = RB // F  # 6

    ch_bin_raw = np.full((F, N_CH_RAW, L + 1), 255, dtype=np.uint8)
    d2_cap_lim = S * RB * RB + 1
    for ai in range(F):
        a0 = ai * a_step_rb
        a1 = (ai + 1) * a_step_rb
        d2 = np.maximum(
            np.maximum(
                S * (a0 * a0 + ch_rlo[:, None] ** 2) + 2 * a0 * ch_rlo[:, None] * ca_ch,
                S * (a0 * a0 + ch_rhi[:, None] ** 2) + 2 * a0 * ch_rhi[:, None] * ca_ch,
            ),
            np.maximum(
                S * (a1 * a1 + ch_rlo[:, None] ** 2) + 2 * a1 * ch_rlo[:, None] * ca_ch,
                S * (a1 * a1 + ch_rhi[:, None] ** 2) + 2 * a1 * ch_rhi[:, None] * ca_ch,
            ),
        )
        d2_c = np.minimum(d2, d2_cap_lim)
        j2_d2 = (J * J) * d2_c
        ub = np.sum(j2_d2[:, :, None] > ch_cuts[:, None, :], axis=2)
        # The displacement from C_+ to C_- interpolates toward B with
        # fraction ds/s_+. Bound the squared distance at both endpoints.
        # sin(phi_+) <= s_+/r, hence alpha >= beta - phi_+.
        db2_hi = np.maximum(
            S * a1 * a1,
            np.maximum(S * (a0 * a0 + RB * RB) + 2 * a0 * RB * ca_ab,
                       S * (a1 * a1 + RB * RB) + 2 * a1 * RB * ca_ab),
        )
        dx = np.maximum(0, db2_hi - d2)
        endpoint = d2 + ceildiv(dx * ch_mix_num[:, None], ch_mix_den[:, None]) - S * ch_neg[:, None]
        d2_end = np.where(ch_s_peak[:, None] > 0, np.maximum(d2, endpoint), d2_cap_lim)
        j2_end = (J * J) * np.minimum(d2_end, d2_cap_lim)
        ub_end = np.sum(j2_end[:, :, None] > ch_direct_cuts[None, None, :], axis=2)
        ub = np.minimum(ub, ub_end)
        ch_bin_raw[ai] = np.where(ub < J, ub, 255).astype(np.uint8)

    has_ch = np.any(ch_bin_raw < 255, axis=(0, 2))
    live_ch = np.where(has_ch)[0]
    old_ch_to_new = np.full(N_CH_RAW, -1, dtype=np.int32)
    old_ch_to_new[live_ch] = np.arange(len(live_ch), dtype=np.int32)
    ch_bin_tbl = np.ascontiguousarray(ch_bin_raw[:, live_ch, :])
    ch_id_live_of_k = old_ch_to_new[ch_id_of_k]
    N_CH = len(live_ch)
    del ch_bin_raw
    log(f"Grid F={F} L={L} N={N} M={M} RB={RB} S={S_bins} D_bins={D_bins} N_K={N_K} N_CH={N_CH}/{N_CH_RAW} LAM={LAM}/{DEN}")

    # --- 4. Exact integer hinge() and regular kernel K_all (F, N_K, L+1) in uint16 ---
    def hinge_int(h, w, delta):
        Ra = h.shape[0]
        t = np.maximum(0, h - delta[:, None])
        i, a = t // step, t % step
        width = 2 * L + 2
        hist = np.zeros((Ra, width), dtype=np.int64)
        j = (i + ix(Ra)[:, None] * width).ravel()
        np.add.at(hist.ravel(), j, (w * (step - a)).ravel())
        np.add.at(hist.ravel(), j + 1, (w * a).ravel())
        c = np.cumsum(hist[:, ::-1], axis=1)
        return np.cumsum(c, axis=1)[:, ::-1][:, 2 : L + 1]

    def build_K_all():
        t_k = time.monotonic()
        u = ix(U)[None, :]
        w_u = 2 * u + 1
        a_i = ix(F)[:, None]
        q_lo = arclo(
            (F * F - a_i * a_i) * U * U - u * u * F * F,
            np.maximum(1, 2 * a_i * u * F * U),
        )
        q_lo[:, 0] = 0
        q_lo[0, :] = 0

        glp1 = ceildiv(G * LAM * P1, DEN * S)
        area_den = 2 * T * U * U
        K_all = np.empty((F, N_K, L + 1), dtype=np.uint16)

        def chord_mask_for(ai, cid_arr):
            live = cid_arr >= 0
            out = np.zeros((len(cid_arr), L + 1), dtype=bool)
            if np.any(live):
                out[live] = ch_bin_tbl[ai, cid_arr[live], :] < 255
            return out

        flat_new = np.where(sk_all == -1)[0]
        if len(flat_new) > 0:
            cid_f = ch_id_live_of_k[flat_new]
            for ai in range(F):
                K_all[ai, flat_new, :] = np.where(chord_mask_for(ai, cid_f), 0, K).astype(np.uint16)

        for sk in range(S_bins):
            rows_k = np.where(sk_all == sk)[0]
            if len(rows_k) == 0:
                continue
            Ra = len(rows_k)
            s_upper = int(s_upper_rb[sk])
            rlo_a = r_lo_all[rows_k][:, None]
            da = delta_all[rows_k]
            cid_sl = ch_id_live_of_k[rows_k]

            # The cosine increases with r >= 1. Its minimum at this lower r
            # occurs at u = sqrt(r^2 - s_upper^2), clipped to the radial bin.
            k_sq = rlo_a * rlo_a - s_upper * s_upper
            vertex_sq = k_sq * (U * U)
            left_sq = (u * RB) ** 2
            right_sq = ((u + 1) * RB) ** 2
            endpoint = np.where(vertex_sq < left_sq, u, u + 1)
            end_num = vertex_sq + (endpoint * RB) ** 2
            end_den = np.maximum(1, 2 * rlo_a * endpoint * RB * U)
            inside = (left_sq <= vertex_sq) & (vertex_sq <= right_sq)
            sqrt_scale = 1024
            root_lo = np.array([isqrt(int(x) * sqrt_scale**2) for x in k_sq[:, 0]], dtype=np.int64)[:, None]
            p_hi = archi(np.where(inside, root_lo, end_num), np.where(inside, sqrt_scale * rlo_a, end_den))
            assert int(p_hi.min()) >= 0 and int(p_hi.max()) <= T // 2 + 1
            total_p = 2 * np.sum(w_u * p_hi, axis=1)[:, None]
            lens_cap = lens_1_s_upper_G(rlo_a, s_upper, RB)

            high = (ix(L - 1)[None, :] + 1) * step + da[:, None]
            for ai in range(F):
                h = p_hi + q_lo[ai]
                coef = np.empty((Ra, L + 1), dtype=np.int64)
                a_p = hinge_int(h, w_u, da) - hinge_int(np.abs(p_hi - q_lo[ai]), w_u, da)
                a_p += np.sum(w_u * (h - 2 * T), axis=1)[:, None] + high * (U * U)
                coef[:, :-2] = a_p + hinge_int(2 * T - h, w_u, da)
                coef[:, -2:] = 2 * np.sum(w_u * np.maximum(0, h - T), axis=1)[:, None]
                assert int(coef.min()) >= 0 and np.all(coef <= total_p)
                # Subtract the guaranteed arc outside D_Z from the enlarged arc.
                # The whole outer unit/radius-s lens is a second upper bound.
                x = np.minimum(lens_cap, ceildiv((total_p - coef) * glp1, area_den))
                assert int(x.min()) >= 0 and int(x.max()) <= 2 * G
                assert int(EXP_LO[x].min()) > 0
                val = ceildiv(K * E, EXP_LO[x])
                assert int(val.min()) >= K and int(val.max()) <= K_REG_MAX
                K_all[ai, rows_k, :] = np.where(chord_mask_for(ai, cid_sl), 0, val).astype(np.uint16)

        log(f"Exact integer K_all built in {time.monotonic() - t_k:.2f}s ({K_all.nbytes / 1e6:.1f} MB)")
        return K_all

    K_all = build_K_all()

    # --- 5. Exact integer state reachability, c_half_lo, and d_bin bounds ---
    reach = np.zeros((F, L_ACT, N), dtype=bool)
    c_half_E = np.zeros((F, L_ACT, N), dtype=np.int32)
    db_lo = np.zeros((F, L_ACT, N), dtype=np.uint8)
    db_hi = np.zeros((F, L_ACT, N), dtype=np.uint8)
    b0_st = ix(N)[None, :] * 2
    b1_st = (ix(N)[None, :] + 1) * 2
    cos_al_hi = HI[ix(L_ACT) * step][:, None]
    cos_al_lo = LO[(ix(L_ACT) + 1) * step][:, None]
    r_grid_sq = S * ((RB + ix(RB + 1)) ** 2)
    db_step = RB // D_bins
    a_step_st = RB // F
    for ai in range(F):
        a0_v = ai * a_step_st
        a1_v = (ai + 1) * a_step_st
        d2_hi = S * (a1_v * a1_v + b1_st * b1_st) + 2 * a1_v * b1_st * cos_al_hi
        d2_lo = S * (a0_v * a0_v + b0_st * b0_st) + 2 * a0_v * b0_st * cos_al_lo
        reach[ai] = d2_hi > S * RB * RB
        r_lo_sl = RB + np.maximum(0, np.searchsorted(r_grid_sq, d2_lo, side="right") - 1)
        r_hi_sl = RB + np.minimum(RB, np.searchsorted(r_grid_sq, d2_hi, side="left"))
        lens_sl = lens_1_s_upper_G(r_lo_sl, b1_st, RB)
        assert int(lens_sl.max()) <= 2 * G
        c_half_E[ai] = EXP_LO[lens_sl].astype(np.int32)
        dl = np.minimum(D_bins - 1, (r_lo_sl - RB) // db_step)
        dh = np.minimum(D_bins - 1, np.maximum(0, ceildiv(r_hi_sl - RB, db_step) - 1))
        db_lo[ai] = dl.astype(np.uint8)
        db_hi[ai] = np.maximum(dl, dh).astype(np.uint8)
    assert int(c_half_E[reach].min()) > 0

    # --- 6. Compact (N, S_bins, M_ACT) geometry cache + boundary weights + enclosure checks ---
    t_b = time.monotonic()
    l_sub = T // M  # 64
    cos_lo_m = np.minimum(S, HI[ix(M_ACT) * l_sub])
    cos_hi_m = LO[(ix(M_ACT) + 1) * l_sub]
    co_mid = cosine(2 * ix(M_ACT) + 1, 2 * M)
    si_mid = cosine(np.abs(M - 2 * ix(M_ACT) - 1), 2 * M)
    ang_cut = (ix(L // 2 - 1) + 1) * (T // L)
    tan_cuts = COS[T // 2 - ang_cut] * E // COS[ang_cut]
    assert np.all(np.diff(tan_cuts) > 0) and np.all(si_mid > 0)

    s_upper_sk_col = s_upper_rb[:, None]
    s1_row_rb = (2 * (ix(N) + 1))[:, None]
    turn_x_sk = s_upper_sk_col * co_mid[None, :]
    turn_y_sk = s_upper_sk_col * si_mid[None, :]

    flat_sq_cuts = S * (flat_cuts[1:] ** 2)
    flat_new_ids = old_to_new[:n_flat]
    per_s_sq = []
    for start_old, arr in per_s_raw:
        n_loc = len(arr) - 1
        per_s_sq.append((S * (arr[1:] ** 2), old_to_new[start_old : start_old + n_loc]))

    ki_sk = np.full((N, S_bins, M_ACT), -1, dtype=np.int16)
    phi_sk = np.zeros((N, S_bins, M_ACT), dtype=np.uint8)
    m_good = np.zeros((N, N), dtype=np.uint16)
    fine_exp = np.empty((N, N, M_ACT), dtype=np.uint16)
    fine_factor_table = fine_lens_factors()
    fine_grid_sq = S * ((RF + ix(RF + 1)) ** 2)
    subangle = (ix(M_ACT)[None, :] * fine_subdiv + ix(fine_subdiv)[:, None]) * (T // (M * fine_subdiv))
    fine_cos_hi = np.minimum(S, HI[subangle])
    k_min_f = np.full(N_K, FINE_E, dtype=np.uint16)

    u8 = ix(8 * N) + 1
    w8 = 2 * ix(8 * N) + 1
    nu_l = ix(M_ACT) * l_sub
    m_idx_row = ix(M_ACT)[None, :]
    part_bi, part_si, part_mi, part_wt = [], [], [], []

    for bi in range(N):
        b0_rb = 2 * bi
        b1_rb = 2 * (bi + 1)
        bm_rb = 2 * bi + 1

        d2_C_hi = S * (b1_rb * b1_rb + s1_row_rb * s1_row_rb) + 2 * b1_rb * s1_row_rb * cos_lo_m[None, :]
        good = d2_C_hi > S * RB * RB
        mg = np.sum(good, axis=1)
        assert np.all(good == (m_idx_row < mg[:, None]))
        m_good[bi] = mg.astype(np.uint16)
        gs, gm = np.where(good)
        gs = gs.astype(np.int64, copy=False)

        b0_f, b1_f = bi * (RF // N), (bi + 1) * (RF // N)
        fine_total = np.zeros(len(gs), dtype=np.int64)
        corner_factor = np.full((N, M_ACT), FINE_E, dtype=np.uint16)
        for radial_sub in range(fine_subdiv):
            subrow = fine_subdiv * gs + radial_sub
            s_lo = subrow * (RF // (fine_subdiv * N))
            radial_weight = 2 * subrow + 1
            for angular_sub in range(fine_subdiv):
                c_hi = fine_cos_hi[angular_sub, gm]
                fine_r2_hi = np.maximum(
                    S * (b0_f * b0_f + s_lo * s_lo) + 2 * b0_f * s_lo * c_hi,
                    S * (b1_f * b1_f + s_lo * s_lo) + 2 * b1_f * s_lo * c_hi,
                )
                fine_r = np.searchsorted(fine_grid_sq, fine_r2_hi, side="left")
                assert np.all(fine_r <= RF)
                factor = fine_factor_table[subrow, fine_r]
                fine_total += radial_weight * factor
                if radial_sub == 0 and angular_sub == 0:
                    corner_factor[gs, gm] = factor
        fine_exp[bi].fill(FINE_E)
        # The h radial shell weights sum to h^2(2i+1); each is repeated
        # for the h equal angle subintervals.
        denom = fine_subdiv**3 * (2 * gs + 1)
        fine_exp[bi, gs, gm] = np.minimum(corner_factor[gs, gm], ceildiv(fine_total, denom))

        d2_upper_hi = np.maximum(
            S * (b0_rb * b0_rb + s_upper_sk_col**2) + 2 * b0_rb * s_upper_sk_col * cos_lo_m[None, :],
            S * (b1_rb * b1_rb + s_upper_sk_col**2) + 2 * b1_rb * s_upper_sk_col * cos_lo_m[None, :],
        )
        den_mid = np.maximum(1, bm_rb * S + turn_x_sk)
        phi_b = np.searchsorted(tan_cuts, (turn_y_sk * E) // den_mid)
        assert np.all(atan_lo(turn_y_sk, den_mid) >= np.maximum(0, phi_b * step - 1))
        assert np.all(atan_hi(turn_y_sk, den_mid) <= np.minimum(T // 2, (phi_b + 1) * step + 1))
        phi_sk[bi] = phi_b.astype(np.uint8)

        # Each valid C remains outside D_A as s grows to the coarse group's
        # upper endpoint. On that region r^2 is increasing with b as well.
        c_lo = cos_hi_m[None, :]
        d2_b0 = S * (b0_rb * b0_rb + s_upper_sk_col**2) + 2 * b0_rb * s_upper_sk_col * c_lo
        d2_lo_sk = np.maximum(S * RB * RB, d2_b0)

        for sk in range(S_bins):
            mg_sk = int(mg[s_cuts[sk] : s_cuts[sk + 1]].max())
            if mg_sk == 0:
                continue
            d2h = d2_upper_hi[sk, :mg_sk]
            d2l = d2_lo_sk[sk, :mg_sk]
            sq_cuts, new_ids = per_s_sq[sk]
            in_act = d2l < sq_cuts[-1]
            loc = np.minimum(len(sq_cuts) - 1, np.searchsorted(sq_cuts, d2l, side="right"))
            fi = np.minimum(n_flat - 1, np.searchsorted(flat_sq_cuts, d2l, side="right"))
            k_row = np.where(in_act, new_ids[loc], flat_new_ids[fi])
            ki_sk[bi, sk, :mg_sk] = k_row.astype(np.int16)

            c_row = ch_id_of_k[k_row]
            assert np.all(d2h <= S * (r_hi_all[k_row] ** 2)), f"r_hi failed at bi={bi}, sk={sk}"
            assert np.all(d2h <= S * (ch_rhi[c_row] ** 2)), f"ch_rhi failed at bi={bi}, sk={sk}"
            assert np.all(S * (r_lo_all[k_row] ** 2) <= d2l), (
                f"r_lo enclosure failed at bi={bi}, sk={sk}"
            )
            assert np.all(S * (ch_rlo[c_row] ** 2) <= d2l), (
                f"ch_rlo enclosure failed at bi={bi}, sk={sk}"
            )
            assert np.all(d2l[~in_act] >= S * (RB + s_upper_rb[sk]) ** 2)
            assert np.all(int(ds_rb[sk]) <= ds_all[k_row]) and np.all(int(ds_rb[sk]) <= ch_ds[c_row])
            c_active = c_row[in_act]
            s1 = int(s_upper_rb[sk])
            ds = int(ds_rb[sk])
            assert np.all(s1 <= ch_s_peak[c_active])
            assert np.all(ds * ch_mix_den[c_active] <= s1 * ch_mix_num[c_active])
            assert np.all(ch_neg[c_active] <= ds * (s1 - ds))

        b1_8 = 8 * (bi + 1)
        Th8 = T - arclo(b1_8 * b1_8 + u8 * u8 - (8 * N) ** 2, 2 * b1_8 * u8)
        assert int(Th8.max()) <= M_ACT * l_sub
        Th_min = Th8.reshape(N, 8).min(axis=1)
        prev = bi * F // N
        if len(gs) > 0:
            assert np.all(reach[prev, gm // M_PER_L, gs]), "Retained sector mapped outside reach!"
        is_part = good & ((nu_l[None, :] + l_sub) > Th_min[:, None])
        ps, pm = np.where(is_part)
        if len(ps) > 0:
            Th_p = Th8.reshape(N, 8)[ps]
            w8_p = w8.reshape(N, 8)[ps]
            cov = np.minimum(l_sub, np.maximum(0, Th_p - nu_l[pm][:, None]))
            W_p = ceildiv(np.sum(w8_p * cov, axis=1), 64 * l_sub)
            assert np.all(W_p <= 2 * ps + 1)
            diff = W_p < (2 * ps + 1)
            if np.any(diff):
                # W_p bounds the covered area, so keep the pointwise bound
                # when using this tighter area in place of the whole sector.
                fine_exp[bi, ps[diff], pm[diff]] = corner_factor[ps[diff], pm[diff]]
                part_bi.append(np.full(int(np.sum(diff)), bi, dtype=np.int32))
                part_si.append(ps[diff].astype(np.int32))
                part_mi.append(pm[diff].astype(np.int32))
                part_wt.append(W_p[diff].astype(np.int32))

        group_min = np.minimum.reduceat(fine_exp[bi], s_cuts_arr, axis=0)
        used = ki_sk[bi] >= 0
        np.minimum.at(k_min_f, ki_sk[bi][used], group_min[used])

    p_bi = np.concatenate(part_bi)
    p_si = np.concatenate(part_si)
    p_mi = np.concatenate(part_mi)
    p_wt = np.concatenate(part_wt)
    p_off = np.zeros(N + 1, dtype=np.int64)
    p_off[1:] = np.cumsum(np.bincount(p_bi, minlength=N))
    del fine_factor_table
    # The sector sum is bounded by its certified area weight times v,
    # since both the true regular factor and any mixed chord weight / v
    # are at most one. Applying the cap still gives at least that bound:
    # each fine factor times the reciprocal row minimum is at least one.
    k_cap = ceildiv(K * FINE_E, k_min_f.astype(np.int64))
    assert np.all(k_cap * k_min_f >= K * FINE_E)
    k_cap = np.minimum(K_REG_MAX, k_cap).astype(np.uint16)[None, :, None]
    n_capped = int(np.sum(K_all > k_cap))
    np.minimum(K_all, k_cap, out=K_all)
    log(f"Applied regular factor cap to {n_capped} coarse angular weights")
    cache_mb = (ki_sk.nbytes + phi_sk.nbytes + m_good.nbytes + fine_exp.nbytes) / 1e6
    log(f"Geometry cache ({cache_mb:.1f} MB) + {fine_subdiv}x{fine_subdiv} subcells + boundary weights + enclosure verified in {time.monotonic() - t_b:.2f}s ({len(p_wt)} partial)")

    def fine_sector_values(bi, v_row, *, exact):
        """Apply the fine lens factor to each next-state weight before grouping."""
        if exact:
            v_fine = np.repeat(v_row.astype(np.int64), M_PER_L, axis=1)
            return (v_fine * fine_exp[bi] + FINE_E - 1) // FINE_E
        v_fine = np.repeat(v_row.astype(np.float64), M_PER_L, axis=1)
        return v_fine * fine_exp[bi] / FINE_E

    # --- 7. Exact integer 4D B-not-in-D_P tax (shifted delta = phi - gamma) ---
    r_mul = LCM // R_H        # 6
    u_mul = LCM // NU         # 4
    a_mul = LCM // F          # 3
    q_mul = LCM // NQ         # 24
    sp_mul = LCM // N_SP      # 12

    ang_step = (T // 2) // NA  # 512
    psi0_abs = ix(NA) * ang_step
    psi1_abs = (ix(NA) + 1) * ang_step
    cos_p0_hi = HI[psi0_abs]
    cos_p0_lo = LO[psi0_abs]
    cos_p1_hi = HI[psi1_abs]
    cos_p1_lo = LO[psi1_abs]
    sin_p0_lo = np.maximum(0, LO[T // 2 - psi0_abs])
    sin_p1_hi = np.maximum(0, HI[T // 2 - psi1_abs])

    spsi0 = (ix(2 * NA) - NA) * ang_step
    spsi1 = spsi0 + ang_step
    abs_idx = np.where(ix(2 * NA) < NA, NA - 1 - ix(2 * NA), ix(2 * NA) - NA)
    u0_n = ix(NU)
    u1_n = ix(NU) + 1
    max_spi_u = np.minimum(N_SP - 1, (u1_n * N_SP - 1) // NU)
    b_sq_cuts = S * ((ix(F + 1) * a_mul) ** 2)

    thP_lo = np.zeros((NQ, NU), dtype=np.int64)
    for iq in range(NQ):
        q1_l = (NQ + iq + 1) * q_mul
        s0_l = u0_n * u_mul
        s1_l = u1_n * u_mul
        t0_p = np.where(s0_l > 0, arclo(q1_l * q1_l + s0_l * s0_l - LCM * LCM, np.maximum(1, 2 * q1_l * s0_l)), 0)
        t1_p = arclo(q1_l * q1_l + s1_l * s1_l - LCM * LCM, 2 * q1_l * s1_l)
        thP_lo[iq] = np.minimum(t0_p, t1_p)

    ap_step = (3 * T // 4) // NAP  # 3072
    ap0_t = ix(NAP) * ap_step
    ap1_t = (ix(NAP) + 1) * ap_step
    lo_P = ap1_t[None, :, None, None] - thP_lo[:, None, :, None]
    hi_P = ap0_t[None, :, None, None] + thP_lo[:, None, :, None]

    r0_h = R_H + ix(R_H)
    r1_h = r0_h + 1
    r0_hl = r0_h * r_mul
    r1_hl = r1_h * r_mul

    def om_lo_fn(dv, rv):
        return arclo(rv * rv + dv * dv - R_H * R_H, 2 * rv * dv)

    om_lo_h = np.minimum(
        np.minimum(om_lo_fn(r0_h[:, None], r0_h[None, :]), om_lo_fn(r0_h[:, None], r1_h[None, :])),
        np.minimum(om_lo_fn(r1_h[:, None], r0_h[None, :]), om_lo_fn(r1_h[:, None], r1_h[None, :])),
    )

    d_step = T // N_DEL  # 1024
    del0_t = ix(N_DEL) * d_step
    del1_t = (ix(N_DEL) + 1) * d_step
    cos_d1_lo = LO[del1_t]
    cos_d0_hi = HI[del0_t]

    def ap_lo_exact(r_v, d_v, del_t):
        c_lo = LO[del_t]
        s_lo = np.maximum(0, LO[np.abs(T // 2 - del_t)])
        s_hi = np.maximum(0, HI[np.abs(T // 2 - del_t)])
        x_hi = r_v * S - d_v * c_lo
        pos = x_hi > 0
        res_pos = atan_lo(d_v * s_lo, np.maximum(1, x_hi))
        res_neg = np.where(x_hi < 0, T - atan_hi(d_v * s_hi, np.maximum(1, -x_hi)), T // 2)
        return np.where(pos, res_pos, res_neg)

    def ap_hi_exact(r_v, d_v, del_t):
        c_hi = HI[del_t]
        s_lo = np.maximum(0, LO[np.abs(T // 2 - del_t)])
        s_hi = np.maximum(0, HI[np.abs(T // 2 - del_t)])
        x_lo = r_v * S - d_v * c_hi
        pos = x_lo > 0
        res_pos = atan_hi(d_v * s_hi, np.maximum(1, x_lo))
        res_neg = np.where(x_lo < 0, T - atan_lo(d_v * s_lo, np.maximum(1, -x_lo)), T // 2)
        return np.where(pos, res_pos, res_neg)

    q_sq_cuts = S * (((NQ + ix(NQ + 1)) * q_mul) ** 2)
    iq_map = np.empty((R_H, R_H, N_DEL), dtype=np.int16)
    iap_lo_map = np.empty((R_H, R_H, N_DEL), dtype=np.int16)
    iap_hi_map = np.empty((R_H, R_H, N_DEL), dtype=np.int16)
    for di in range(R_H):
        d0, d1 = r0_hl[di], r1_hl[di]
        r0c, r1c = r0_hl[:, None], r1_hl[:, None]
        cl = cos_d1_lo[None, :]
        q2_hi = np.maximum(
            np.maximum(S * (r0c * r0c + d0 * d0) - 2 * r0c * d0 * cl, S * (r1c * r1c + d0 * d0) - 2 * r1c * d0 * cl),
            np.maximum(S * (r0c * r0c + d1 * d1) - 2 * r0c * d1 * cl, S * (r1c * r1c + d1 * d1) - 2 * r1c * d1 * cl),
        )
        iq_map[di] = np.searchsorted(q_sq_cuts[1:], q2_hi, side="left")
        ap_lo_m = np.minimum(ap_lo_exact(r1c, d0, del0_t[None, :]), ap_lo_exact(r1c, d0, del1_t[None, :]))
        ap_hi_m = np.maximum(ap_hi_exact(r0c, d1, del0_t[None, :]), ap_hi_exact(r0c, d1, del1_t[None, :]))
        has_crit = (d1 < r0c) & (cos_d1_lo[None, :] * r0c <= d1 * S) & (d1 * S <= cos_d0_hi[None, :] * r0c)
        ap_crit_hi = T // 2 - arclo(d1, np.maximum(d1, r0c))
        ap_hi_m = np.where(has_crit, np.maximum(ap_hi_m, ap_crit_hi), ap_hi_m)
        iap_lo_m = ap_lo_m // ap_step
        iap_hi_m = np.maximum(iap_lo_m, ceildiv(ap_hi_m, ap_step) - 1)
        iap_lo_map[di] = iap_lo_m
        iap_hi_map[di] = iap_hi_m

    g_step = (T // 2) // N_GAM  # 512
    gam0_t = ix(N_GAM) * g_step
    gam1_t = (ix(N_GAM) + 1) * g_step
    k_sdel = np.arange(-N_DEL, N_DEL // 2, dtype=np.int64)
    sd0_t = k_sdel * d_step
    sd1_t = (k_sdel + 1) * d_step
    abs_k_del = np.where(k_sdel < 0, -1 - k_sdel, k_sdel)
    phi_lo_gs = gam0_t[:, None] + sd0_t[None, :]
    phi_hi_gs = gam1_t[:, None] + sd1_t[None, :]
    abs_phi_lo = np.where(
        (phi_lo_gs <= 0) & (phi_hi_gs >= 0),
        0,
        np.minimum(np.abs(phi_lo_gs), np.abs(phi_hi_gs)),
    )
    hi_cos_abs_phi = HI[np.minimum(T, abs_phi_lo)]
    sp_sq_cuts = S * ((ix(N_SP + 1) * sp_mul) ** 2)
    ann_w_h = 2 * r0_h + 1

    def compute_exact_tax_dp(v_int, n_b_tax=64):
        """Exact 64-bit integer 4D B-not-in-D_P terminal-chord tax w_bud (N, J, D_bins)."""
        t_tx = time.monotonic()
        glp1 = ceildiv(G * LAM * P1, DEN * S)
        v_coarse = ceildiv(v_int.reshape(F, L_ACT, NU, N // NU).max(axis=3).astype(np.int64), STEP_H)
        y_den_h = 2 * T * NU * NU
        assert NU * NU * T * glp1 < 2**63
        H_base = np.zeros((R_H, N_SP), dtype=np.int64)
        H_exc = np.zeros((R_H, NQ, NAP, N_SP), dtype=np.int64)

        for ri in range(R_H):
            r0_l, r1_l = r0_hl[ri], r1_hl[ri]
            thA = np.minimum(T // 2, cap_hi(r0_l, u0_n * u_mul, u1_n * u_mul, LCM))
            d_abs = np.minimum(ang_step, np.maximum(0, thA[:, None] - psi0_abs[None, :]))
            pos = d_abs > 0
            if not np.any(pos):
                continue
            iu, iv = np.where(pos)
            s0_l, s1_l = u0_n[iu] * u_mul, u1_n[iu] * u_mul
            c0h = cos_p0_hi[iv]
            s_vtx_lo, s_vtx_hi = (r0_l * c0h) // S, ceildiv(r0_l * c0h, S)
            d2_lo = np.minimum(
                S * (r0_l * r0_l + s0_l * s0_l) - 2 * r0_l * s0_l * c0h,
                S * (r0_l * r0_l + s1_l * s1_l) - 2 * r0_l * s1_l * c0h,
            )
            in_v = (s_vtx_hi > s0_l) & (s_vtx_lo < s1_l)
            d2_v = (r0_l * r0_l) * (S - ceildiv(c0h * c0h, S))
            b2_lo = np.maximum(0, np.where(in_v, np.minimum(d2_lo, d2_v), d2_lo))
            c1l = cos_p1_lo[iv]
            b2_hi = np.minimum(
                S * LCM * LCM,
                np.maximum(
                    S * (r1_l * r1_l + s0_l * s0_l) - 2 * r1_l * s0_l * c1l,
                    S * (r1_l * r1_l + s1_l * s1_l) - 2 * r1_l * s1_l * c1l,
                ),
            )
            ai_lo = np.minimum(F - 1, np.maximum(0, np.searchsorted(b_sq_cuts, b2_lo, side="right") - 1))
            ai_hi = np.minimum(F - 1, np.maximum(ai_lo, np.searchsorted(b_sq_cuts, b2_hi, side="left") - 1))

            t_lo = psi0_abs[iv] + atan_lo(s0_l * sin_p0_lo[iv], r1_l * S - s0_l * cos_p0_lo[iv])
            den_thi = r0_l * S - s1_l * cos_p1_hi[iv]
            assert int(den_thi.min()) > 0
            t_hi = psi1_abs[iv] + atan_hi(s1_l * sin_p1_hi[iv], den_thi)
            ti_lo = np.minimum(L_ACT - 1, t_lo // step)
            ti_hi = np.minimum(L_ACT - 1, np.maximum(ti_lo, ceildiv(t_hi, step) - 1))

            wl = np.zeros(len(iu), dtype=np.int64)
            for da_o in range(int((ai_hi - ai_lo).max()) + 1):
                ac = np.minimum(ai_hi, ai_lo + da_o)
                for dt_o in range(int((ti_hi - ti_lo).max()) + 1):
                    tc = np.minimum(ti_hi, ti_lo + dt_o)
                    np.maximum(wl, v_coarse[ac, tc, iu], out=wl)

            wl_abs = np.zeros((NU, NA), dtype=np.int64)
            wl_abs[iu, iv] = wl
            wl_s = wl_abs[:, abs_idx]

            a_lo = np.maximum(spsi0[None, :], -thA[:, None])
            a_hi = np.minimum(spsi1[None, :], thA[:, None])
            cov_A = np.maximum(0, a_hi - a_lo)
            w_u = (2 * u0_n + 1)[:, None]

            hist_b = np.zeros((N_SP, D_H + 1), dtype=np.int64)
            np.add.at(hist_b, (max_spi_u[:, None], wl_s), w_u * cov_A)
            hist_b = np.cumsum(hist_b[::-1, :], axis=0)[::-1, :]
            raw_b = np.cumsum(hist_b[:, :0:-1], axis=1)[:, ::-1]
            Y_b = ceildiv(raw_b * glp1, y_den_h)
            assert int(Y_b.max()) <= 2 * G
            H_base[ri] = ceildiv(STEP_H * np.sum(E - EXP_LO[Y_b], axis=1), E // E_H)

            act_u = np.where(thA > 0)[0]
            al = a_lo[act_u][None, None, :, :]
            ah = a_hi[act_u][None, None, :, :]
            lp = lo_P[:, :, act_u, :]
            hp = hi_P[:, :, act_u, :]
            rem_P = np.where((ah > al) & (hp > lp), np.maximum(0, np.minimum(ah, hp) - np.maximum(al, lp)), 0)
            rem_wt = (rem_P * w_u[act_u][None, None, :, :]).reshape(NQ * NAP, -1)
            sp_c = np.broadcast_to(max_spi_u[act_u][:, None], (len(act_u), 2 * NA)).ravel()
            wl_c = wl_s[act_u].ravel()
            nz = rem_wt.max(axis=0) > 0
            if not np.any(nz):
                H_exc[ri] = H_base[ri][None, None, :]
                continue
            rem_nz, sp_nz, wl_nz = rem_wt[:, nz], sp_c[nz], wl_c[nz]
            for idx_qp in range(NQ * NAP):
                iq, iap = divmod(idx_qp, NAP)
                rv = rem_nz[idx_qp]
                m = rv > 0
                if not np.any(m):
                    H_exc[ri, iq, iap] = H_base[ri]
                    continue
                hd = np.zeros((N_SP, D_H + 1), dtype=np.int64)
                np.add.at(hd, (sp_nz[m], wl_nz[m]), rv[m])
                hd = np.cumsum(hd[::-1, :], axis=0)[::-1, :]
                raw_net = raw_b - np.cumsum(hd[:, :0:-1], axis=1)[:, ::-1]
                assert int(raw_net.min()) >= 0
                Y_net = ceildiv(raw_net * glp1, y_den_h)
                H_exc[ri, iq, iap] = ceildiv(STEP_H * np.sum(E - EXP_LO[Y_net], axis=1), E // E_H)

        H_d_r_del = np.empty((R_H, R_H, N_DEL, N_SP), dtype=np.int32)
        for di in range(R_H):
            iq_m = iq_map[di]
            ilo = iap_lo_map[di]
            ihi = iap_hi_map[di]
            valid = (iq_m < NQ) & (ihi < NAP)
            out = np.broadcast_to(H_base[:, None, :], (R_H, N_DEL, N_SP)).copy()
            if np.any(valid):
                vr, vk = np.where(valid)
                viq, vlo, vhi = iq_m[vr, vk], ilo[vr, vk], ihi[vr, vk]
                best_h = np.zeros((len(vr), N_SP), dtype=np.int64)
                for o in range(int((vhi - vlo).max()) + 1):
                    np.maximum(best_h, H_exc[vr, viq, np.minimum(vhi, vlo + o)], out=best_h)
                out[vr, vk] = best_h
            H_d_r_del[di] = out.astype(np.int32)
        del H_exc

        assert N % n_b_tax == 0 and LCM % n_b_tax == 0
        b_mul = LCM // n_b_tax
        db_r_step_h = R_H // D_bins
        denom_big_h = 2 * T * R_H * R_H * E_H * DEN * S
        terminal_slack = denom_big_h
        w_dp_c = np.zeros((n_b_tax, J, D_bins), dtype=np.int64)

        for bc in range(n_b_tax):
            b0_l, b1_l = bc * b_mul, (bc + 1) * b_mul
            th_hi = np.minimum(T // 2, cap_hi(r0_hl, b0_l, b1_l, LCM))
            act_r = np.where(th_hi > 0)[0]
            if len(act_r) == 0:
                continue
            r0a, tha, awa = r0_hl[act_r], th_hi[act_r], ann_w_h[act_r]
            sp2_lo = S * ((r0a - b1_l) ** 2)[:, None, None] + 2 * r0a[:, None, None] * b0_l * np.maximum(0, S - hi_cos_abs_phi[None, :, :])
            spi = np.minimum(N_SP - 1, np.maximum(0, np.searchsorted(sp_sq_cuts, sp2_lo, side="right") - 1))
            win_lo = (-tha[:, None] - gam1_t[None, :])[:, :, None]
            win_hi = (tha[:, None] - gam0_t[None, :])[:, :, None]
            d_lo = np.maximum(sd0_t[None, None, :], win_lo)
            d_hi = np.minimum(sd1_t[None, None, :], win_hi)
            base_w = np.maximum(0, d_hi - d_lo)
            has_w = d_hi > d_lo

            max_di_all = int(np.sum(r0_hl <= (b1_l + LCM))) - 1
            M_dp = np.zeros((max_di_all + 1, N_GAM), dtype=np.int64)
            for di in range(max_di_all + 1):
                om = om_lo_h[di, act_r][:, None, None]
                ov_p = np.where(has_w, np.maximum(0, np.minimum(d_hi, om) - np.maximum(d_lo, -om)), 0)
                rem = base_w - ov_p
                H_dp_cell = awa[:, None, None] * H_d_r_del[di, act_r[:, None, None], abs_k_del[None, None, :], spi].astype(np.int64)
                M_dp[di] = np.sum(H_dp_cell * rem, axis=(0, 2))
            M_dp_pref = np.maximum.accumulate(M_dp, axis=1)

            for ji in range(J):
                u_l = (ji + 1) * (LCM // J)
                max_di = int(np.sum(r0_hl <= (b1_l + u_l))) - 1
                if max_di < 0:
                    continue
                dis = ix(max_di + 1)
                gam_hi = np.minimum(T // 2, cap_hi(r0_hl[dis], b0_l, b1_l, u_l))
                g_idx = np.minimum(N_GAM - 1, np.maximum(0, ceildiv(gam_hi, g_step) - 1))
                for db in range(D_bins):
                    ds, de = db * db_r_step_h, min(max_di + 1, (db + 1) * db_r_step_h)
                    if ds >= de:
                        continue
                    b_dp = int(M_dp_pref[dis[ds:de], g_idx[ds:de]].max())
                    if b_dp > 0:
                        numerator = b_dp * LAM * P1
                        budget = numerator // denom_big_h + 1
                        w_dp_c[bc, ji, db] = budget
                        terminal_slack = min(terminal_slack, budget * denom_big_h - numerator)
        del H_d_r_del
        w_bud = np.repeat(w_dp_c, N // n_b_tax, axis=0)
        w_bud = np.maximum.accumulate(w_bud, axis=1)
        w_max = w_bud[:, J - 1, :].max(axis=1)
        log(f"Exact integer 4D B-not-in-D_P tax built in {time.monotonic() - t_tx:.2f}s (w_max={w_max.min()}..{w_max.max()})")
        assert terminal_slack > 0
        return w_bud, w_max, terminal_slack, denom_big_h

    # --- 8. Sparse grouping for the angular transfer sums ---
    block_size = 128
    histogram_bound = 2 * N * N * M * D
    assert histogram_bound < 2**52
    all_moduli = tuple(p for p, _ in MODULI_AND_ROOTS)
    crt_modulus = all_moduli[0] * all_moduli[1] * all_moduli[2]
    assert histogram_bound * max(K, K_REG_MAX) < crt_modulus < 2**63

    def make_grouping(n_groups, lookup=None):
        half_count = L // 2
        pair_keys = []
        slot_keys = []
        bins_by_b = []
        pair_offset = 0
        slot_offset = 0
        for bi in range(N):
            group = ki_sk[bi].astype(np.int32)
            if lookup is not None:
                group = np.where(group >= 0, lookup[np.maximum(group, 0)], -1)
            live = np.flatnonzero(group.ravel() >= 0).astype(np.int32)
            rows, pair_idx = np.unique(group.ravel()[live], return_inverse=True)
            occupied = pair_idx * half_count + phi_sk[bi].ravel()[live]
            slots, dest = np.unique(occupied, return_inverse=True)
            pair_keys.append(rows * N + bi)
            assert (pair_offset + len(rows)) * half_count < 2**31
            slot_keys.append((pair_offset * half_count + slots).astype(np.int32))
            end = slot_offset + len(slots)
            bins_by_b.append((slot_offset, end, live, dest.astype(np.int32)))
            pair_offset += len(rows)
            slot_offset = end

        keys = np.concatenate(pair_keys)
        del pair_keys
        order = np.argsort(keys)
        ordered_k = keys[order] // N
        ordered_b = keys[order] % N
        inverse_order = np.argsort(order).astype(np.int32)
        slots = np.concatenate(slot_keys)
        del slot_keys
        slot_to_pair = inverse_order[slots // half_count]
        assert slot_offset < 2**31
        by_pair = np.argsort(slot_to_pair).astype(np.int32)
        slot_pairs = slot_to_pair[by_pair]
        slot_angles = slots[by_pair] % half_count
        del slots, slot_to_pair, inverse_order, keys, order
        blocks = []
        for k0 in range(0, n_groups, block_size):
            k1 = min(k0 + block_size, n_groups)
            i0, i1 = np.searchsorted(ordered_k, (k0, k1))
            if i0 < i1:
                b_indices, b_local = np.unique(ordered_b[i0:i1], return_inverse=True)
                slot0, slot1 = np.searchsorted(slot_pairs, (i0, i1))
                dense_pos = (slot_pairs[slot0:slot1] - i0) * half_count + slot_angles[slot0:slot1]
                blocks.append((
                    k0, k1, ordered_k[i0:i1] - k0, b_indices, b_local,
                    by_pair[slot0:slot1].astype(np.int32), dense_pos.astype(np.int32),
                ))
        assert max(pair_offset, slot_offset) < 2**31
        log(f"Angular grouping for {n_groups} rows: {pair_offset} live pairs and {slot_offset} occupied bins")
        return slot_offset, bins_by_b, blocks

    reg_group = make_grouping(N_K)
    chord_group = make_grouping(N_CH, ch_id_live_of_k)
    full_w_int = (2 * ix(N) + 1)[:, None]

    def make_histogram(group, *, v=None, wd=None, exact, rounded_fine=False):
        """Collect the fine area weights into one histogram per supported (row,b)."""
        assert (v is None) != (wd is None)
        slot_count, bins_by_b, _ = group
        dtype = np.uint32 if exact else np.float32
        hist = np.empty(slot_count, dtype=dtype)
        if v is not None:
            by_radius = np.ascontiguousarray(v.transpose(0, 2, 1))
        else:
            chord_weights = full_w_int * wd[:, None]
        for bi, (start, end, live, dest) in enumerate(bins_by_b):
            if start == end:
                continue
            a0, a1 = p_off[bi], p_off[bi + 1]
            si, mi = p_si[a0:a1], p_mi[a0:a1]
            good = m_idx_row < m_good[bi][:, None]
            if v is not None:
                weights = fine_sector_values(bi, by_radius[bi * F // N], exact=exact or rounded_fine)
                vals = full_w_int * weights
                vals[si, mi] = p_wt[a0:a1] * weights[si, mi]
            else:
                vals = np.broadcast_to(chord_weights, (N, M_ACT)).copy()
                vals[si, mi] = p_wt[a0:a1] * wd[si]
            vals *= good
            by_coarse = np.add.reduceat(vals, s_cuts_arr, axis=0)
            used = by_coarse.ravel()[live]
            count = end - start
            # Exact histograms add only nonnegative integers. Their total per b
            # is <= histogram_bound, so binary64 bincount sums are exact.
            group_counts = np.bincount(dest, weights=used, minlength=count)
            if exact:
                assert group_counts.min(initial=0) >= 0 and group_counts.max(initial=0) < 2**32
            hist[start:end] = group_counts
        return hist

    def factor_weights(w_bud, db):
        wd = w_bud[:, J - 1, db].copy()
        pos = wd > 0
        ps = np.zeros(J, dtype=np.int64)
        if np.any(pos):
            ps = np.max(ceildiv(K * w_bud[pos, :, db], wd[pos, None]), axis=0)
            ps = np.maximum.accumulate(ps)
            ps[J - 1] = K
        assert np.all(wd[:, None] * ps[None, :] >= K * w_bud[:, :, db])
        return wd, ps

    def chord_kernel(ps):
        return np.where(ch_bin_tbl < 255, ps[np.minimum(J - 1, ch_bin_tbl)], 0).astype(np.uint16)

    # --- 9. Untrusted candidate, then exact transfer checks ---
    def propose_v():
        t_p = time.monotonic()
        low_bases = angular_bases(L, L_ACT, modes=65)
        mid_bases = angular_bases(L, L_ACT, modes=L // 2)
        full_bases = angular_bases(L, L_ACT, modes=L)
        area_scale = (LAM * P1 / (DEN * S)) / (2.0 * N * N * M * K)
        spectra = [kernel_spectrum(K_all[:, k0:k1, :], low_bases[0]) for k0, k1, *_ in reg_group[2]]

        def apply_regular(v, bases, *, rounded_fine=False):
            state_weights = np.clip(np.ceil(v), 1, D).astype(np.int32) if rounded_fine else v
            hist = make_histogram(reg_group, v=state_weights, exact=False, rounded_fine=rounded_fine)
            cached = spectra if bases is low_bases else None
            return angular_sum(K_all, hist, N, reg_group[2], bases, cached_kernel=cached) * area_scale

        a_f = (ix(F) + 0.5) / F
        b_f = (ix(N) + 0.5) / N
        v0_b = 0.01 + 1.68 * b_f - 0.90 * b_f * b_f + 0.23 * b_f**3
        v0_ab = v0_b[None, :] * (1.0 - 0.35 * a_f[:, None] * (1.0 - 0.5 * b_f[None, :] ** 2))
        v = np.broadcast_to(v0_ab[:, None, :], (F, L_ACT, N)).astype(np.float32).copy()
        v *= np.float32(D / float(v[reach].max()))

        for it in range(4):
            y = apply_regular(v, low_bases)
            rho = float(y[reach].max()) / D
            ratio = float((y[reach] / np.maximum(v[reach], np.float32(1e-6))).max())
            log(f"approx(reg) it={it}: rho={rho:.6f}, max(y/v)={ratio:.6f}")
            v = (y / np.float32(rho)).astype(np.float32)
            del y

        v_tmp = np.minimum(D, np.maximum(1, np.ceil(v))).astype(np.int32)
        w_bud, w_max, _, _ = compute_exact_tax_dp(v_tmp, n_b_tax=96)
        del v_tmp
        ghost = np.zeros((F, L_ACT, N), dtype=np.float32)
        for db in range(D_bins):
            wd, ps = factor_weights(w_bud, db)
            if not wd.any():
                continue
            hist = make_histogram(chord_group, wd=wd, exact=False)
            gh_d = angular_sum(chord_kernel(ps), hist, N, chord_group[2], full_bases) * area_scale
            mask = (db >= db_lo) & (db <= db_hi)
            np.maximum(ghost, np.where(mask, gh_d, np.float32(0.0)), out=ghost)

        w_fl = (w_max * 105) // 100 + 4
        for it, bases in enumerate((low_bases, low_bases, mid_bases, full_bases, full_bases)):
            if it == 2:
                spectra.clear()
            y = apply_regular(v, bases, rounded_fine=it >= 3)
            y += ghost
            for ai in range(F):
                fl_sl = ceildiv(w_fl[None, :] * E, c_half_E[ai].astype(np.int64)).astype(np.float32)
                np.maximum(y[ai], fl_sl, out=y[ai])
            rho = float(y[reach].max()) / D
            ratio = float((y[reach] / np.maximum(v[reach], np.float32(1e-6))).max())
            log(f"approx(full) it={it}: rho={rho:.6f}, max(y/v)={ratio:.6f}")
            v = (y / np.float32(rho)).astype(np.float32)
            del y

        v_cand = np.minimum(D, np.maximum(1, np.ceil(v))).astype(np.int32)
        for ai in range(F):
            fl_sl = ceildiv(w_fl[None, :] * E, c_half_E[ai].astype(np.int64))
            v_cand[ai] = np.minimum(D, np.maximum(v_cand[ai], fl_sl)).astype(np.int32)
        log(f"Proposal v ready in {time.monotonic() - t_p:.2f}s (range {v_cand.min()}..{v_cand.max()})")
        return v_cand

    v_cand = propose_v()
    gc.collect()
    w_bud, w_max, terminal_slack, terminal_den = compute_exact_tax_dp(v_cand, n_b_tax=96)
    assert np.all(v_cand > 0) and int(v_cand.max()) <= D and int(w_max.max()) <= D
    for ai in range(F):
        assert np.all((w_max[None, :] * E <= c_half_E[ai].astype(np.int64) * v_cand[ai].astype(np.int64))[reach[ai]]), (
            "Floor bound violated!"
        )
    log("Floor inequality w_max * E <= c_half_E * v CERTIFIED on all reachable states!")

    w_d_arr = np.zeros((D_bins, N), dtype=np.int64)
    psi_d_arr = np.zeros((D_bins, J), dtype=np.int64)
    for db in range(D_bins):
        w_d_arr[db], psi_d_arr[db] = factor_weights(w_bud, db)
    log("Factored exact integer chord tables w_d * psi_d >= K * w_bud CERTIFIED!")

    modular_bases = [angular_bases(L, L_ACT, modulus_and_root=pair) for pair in MODULI_AND_ROOTS]
    max_bound = histogram_bound * max(K, K_REG_MAX)

    def exact_angular_sum(kernel, hist, blocks, label):
        assert int(kernel.max(initial=0)) <= max(K, K_REG_MAX) < min(all_moduli)
        assert hist.min(initial=0) >= 0 and hist.max(initial=0) <= histogram_bound
        answer = None
        product = 1
        for p, bases in zip(all_moduli, modular_bases):
            t_pr = time.monotonic()
            residue = angular_sum(kernel, hist, N, blocks, bases, p=p)
            if answer is None:
                answer = residue
            else:
                residue -= answer % p
                residue *= pow(product, -1, p)
                residue %= p
                answer += product * residue
            product *= p
            log(f"  {label}, mod {p}: {time.monotonic() - t_pr:.2f}s")
        assert int(answer.min()) >= 0 and int(answer.max()) <= max_bound
        return answer

    regular_hist = make_histogram(reg_group, v=v_cand, exact=True)
    y_reg = exact_angular_sum(K_all, regular_hist, reg_group[2], "regular")
    del regular_hist

    spot_bis = (0, N // 3, 2 * N // 3, N - 1)
    spot_aals = ((0, 0), (F // 2, L_ACT // 3), (F - 1, 2 * L_ACT // 3), (F - 1, L_ACT - 1))
    spot_reg = {(ai, al, bi): int(y_reg[ai, al, bi]) for ai, al in spot_aals for bi in spot_bis}
    spot_ch = {}
    Y_ch_max = np.zeros((F, L_ACT, N), dtype=np.int64)
    for db, (wd, ps) in enumerate(zip(w_d_arr, psi_d_arr)):
        if np.any(wd):
            hist = make_histogram(chord_group, wd=wd, exact=True)
            y_ch = exact_angular_sum(chord_kernel(ps), hist, chord_group[2], f"chord {db}")
            del hist
            for ai in range(F):
                mask = (db >= db_lo[ai]) & (db <= db_hi[ai])
                np.maximum(Y_ch_max[ai], np.where(mask, y_ch[ai], 0), out=Y_ch_max[ai])
            for ai, al in spot_aals:
                for bi in spot_bis:
                    spot_ch[(db, ai, al, bi)] = int(y_ch[ai, al, bi])
            del y_ch
        else:
            for ai, al in spot_aals:
                for bi in spot_bis:
                    spot_ch[(db, ai, al, bi)] = 0

    worst_ratio = 0.0
    worst_state = None
    failing_states = 0
    minimum_slack = D * Z0
    for ai in range(F):
        rch = reach[ai]
        if np.any(rch):
            y_tot_sl = y_reg[ai] + Y_ch_max[ai]
            rhs = v_cand[ai].astype(np.int64) * Z0
            slack = rhs[rch] - y_tot_sl[rch]
            failing_states += int(np.count_nonzero(slack <= 0))
            minimum_slack = min(minimum_slack, int(slack.min()))
            ratios = y_tot_sl[rch] / rhs[rch]
            local = int(np.argmax(ratios))
            if float(ratios[local]) > worst_ratio:
                worst_ratio = float(ratios[local])
                al, bi = np.unravel_index(np.flatnonzero(rch)[local], rch.shape)
                worst_state = ai, int(al), int(bi), int(y_tot_sl[al, bi]), int(rhs[al, bi])
    del y_reg, Y_ch_max
    log(f"Reachable states checked = {np.count_nonzero(reach)}")
    log(f"Worst contraction ratio = {worst_ratio:.8f}, minimum integer slack = {minimum_slack}")
    log(f"Minimum terminal-budget slack over positive bounds = {terminal_slack}/{terminal_den}")
    log(f"Worst state (a, alpha, b, lhs, rhs) = {worst_state}; failures = {failing_states}")

    # --- 10. Direct ungrouped spot checks (16 states, BOTH signs, exact equality) ---
    s_col = ix(N)[:, None]
    s_to_sk = np.empty(N, dtype=np.int64)
    for sk in range(S_bins):
        s_to_sk[s_cuts[sk] : s_cuts[sk + 1]] = sk
    for bi in spot_bis:
        good = m_idx_row < m_good[bi][:, None]
        kb = np.where(good, ki_sk[bi, s_to_sk, :].astype(np.int64), -1)
        pb = phi_sk[bi, s_to_sk, :].astype(np.int64)
        k_safe = np.maximum(0, kb)
        c_live = np.where(good, ch_id_live_of_k[k_safe], -1)
        c_safe = np.maximum(0, c_live)
        wt_sec = np.broadcast_to(full_w_int, (N, M_ACT)).copy()
        a0, a1 = p_off[bi], p_off[bi + 1]
        if a1 > a0:
            wt_sec[p_si[a0:a1], p_mi[a0:a1]] = p_wt[a0:a1].astype(np.int64)
        next_v = fine_sector_values(bi, v_cand[bi * F // N].T, exact=True).astype(np.int64)
        for ai, al in spot_aals:
            tot_r = 0
            tot_c = [0] * D_bins
            for turn in (al - pb, al + pb + 1):
                turn = np.minimum(np.abs(turn), 2 * L - np.abs(turn))
                ke = K_all[ai, k_safe, turn].astype(np.int64)
                tot_r += int(np.sum(good * wt_sec * ke * next_v))
                cb = ch_bin_tbl[ai, c_safe, turn]
                is_c = (c_live >= 0) & (cb < 255)
                cb_s = np.minimum(J - 1, cb)
                for db in range(D_bins):
                    if w_d_arr[db].max() == 0:
                        continue
                    pe = np.where(is_c, psi_d_arr[db, cb_s], 0)
                    tot_c[db] += int(np.sum(good * wt_sec * pe * w_d_arr[db][s_col]))
            assert tot_r == spot_reg[(ai, al, bi)], f"Reg spot mismatch at {(ai, al, bi)}"
            for db in range(D_bins):
                assert tot_c[db] == spot_ch[(db, ai, al, bi)], f"Chord spot mismatch at {(db, ai, al, bi)}"
    log("All 16 direct ungrouped spot checks (reg + all D_bins chords) PASSED EXACTLY!")
    assert minimum_slack > 0, "Strict contraction failed!"
    return Fraction(LAM, DEN)


_DIRECTIONS = (1, 2, 2, 3)
_SIGNED_TESTS = ("link", "single", "adjacent", "flanks", "all")
_PROB_SCALE = 10**9
_SERIES_SCALE = 10**12
_MASS_SCALE = 10**8
_SCORE_SCALE = 10**4
_SIGNED_SCALE = 10**7
_EXP_GRID = 10**6
_FAILED = ((), (1,), (2,), (3,), (1, 5), (1, 2), (2, 3), (2, 4), (2, 3, 4))
assert _SERIES_SCALE * 4**31 <= factorial(31)


def _ceildiv(num, den):
    return -((-num) // den)


def _hex_rows(n):
    # In cell (i,j), type t has center (i+t/3,j+t/3)/n. The
    # hexagon's slanted sides give -3n < 3(i+j)+2t < 3n.
    return {
        t: [(max(-n, -n-i-(t-1)), min(n-1, n-i-t)) for i in range(-n, n)]
        for t in (1, 2)
    }


def hex_coverage(n):
    """Return certain-reach counts in direction (1,1). Inactive tiles are zero."""
    assert isinstance(n, int) and n > 0
    rows = _hex_rows(n)
    # Vertex offsets from each centroid, in the same 1/(3n) units as u,v.
    vertices = {1: ((-1, -1), (2, -1), (-1, 2)), 2: ((1, 1), (-2, 1), (1, -2))}
    # The squared distance is separately convex on the two triangles.
    # A corner displacement (u,v) is at most one at spacing 19/25 iff
    # 361*(u^2+uv+v^2) <= 27*625*n^2.
    limit = 27*625*n*n // 361
    by_offset = {}
    # The two same-type vertex-difference sets agree by central reflection.
    for source_t, target_t in ((2, 1), (1, 1), (1, 2)):
        offset = target_t-source_t
        differences = {(x2-x1, y2-y1) for x1, y1 in vertices[source_t] for x2, y2 in vertices[target_t]}
        allowed = {}
        for k in range(1-n, 3*n):
            u_center = 3*k + offset
            low, high = 1-2*n, 2*n-1
            for dx, dy in differences:
                u = u_center+dx
                discriminant = 4*limit-3*u*u
                if discriminant < 0:
                    break
                root = isqrt(discriminant)
                # At b=J-j, the corner-pair value 2v+u is 6b+shift.
                shift = 6*n+2*(offset+dy)+u
                low = max(low, _ceildiv(-root-shift, 6))
                high = min(high, (root-shift)//6)
                if low > high:
                    break
            else:
                allowed[k] = (low, high)
        by_offset[offset] = allowed

    start_j = min(-n, -n-max(high for allowed in by_offset.values() for _, high in allowed.values()))
    stop_j = max(n-1, n+1-min(low for allowed in by_offset.values() for low, _ in allowed.values()))
    coverage = {}
    for t in (1, 2):
        counts_t = []
        for i, (source_lo, source_hi) in enumerate(rows[t], start=-n):
            impulses = [0] * (stop_j-start_j+1)
            for target_t in (1, 2):
                allowed = by_offset[target_t-t]
                for target_i, (target_lo, target_hi) in enumerate(rows[target_t], start=-n):
                    span = allowed.get(target_i+n-i)
                    if span is None:
                        continue
                    lo, hi = span
                    # For J in [target_lo,target_hi] and b in [lo,hi],
                    # j=J-b counts the convolution of two integer intervals.
                    begin = target_lo-hi-start_j
                    width = hi-lo+1
                    target_width = target_hi-target_lo+1
                    impulses[begin] += 1
                    impulses[begin+width] -= 1
                    impulses[begin+target_width] -= 1
                    impulses[begin+width+target_width] += 1

            counts_row = [0] * (2*n)
            slope = count = 0
            for j in range(start_j, source_hi+1):
                slope += impulses[j-start_j]
                count += slope
                if j >= source_lo:
                    counts_row[j+n] = count
            counts_t.append(counts_row)
        coverage[t] = counts_t
    return coverage


def _coverage_arrays(n):
    """Coverage in the six lattice directions, in positive rotation order."""
    coverage = hex_coverage(n)
    base = {t: np.asarray(coverage[t], dtype=np.int64) for t in (1, 2)}
    del coverage
    tiles = np.arange(-n, n, dtype=np.int64)
    counts = np.empty((6, 6*n*n), dtype=np.int64)
    start = 0
    for t in (1, 2):
        i, j = np.nonzero(np.abs(3*(tiles[:, None]+tiles[None, :])+2*t) < 3*n)
        i -= n
        j -= n
        same, other = base[t], base[3-t]
        stop = start+len(i)
        counts[0, start:stop] = same[i+n, j+n]
        counts[1, start:stop] = other[i+j+t-1+n, n-i-1]
        counts[2, start:stop] = same[j+n, n-i-j-t]
        counts[3, start:stop] = other[n-i-1, n-j-1]
        counts[4, start:stop] = same[n-i-j-t, i+n]
        counts[5, start:stop] = other[n-j-1, i+j+t-1+n]
        start = stop
    assert start == 6*n*n
    assert int(counts.min()) > 0 and int(counts.max()) <= 6*n*n
    return counts


def _poisson_mass(lambda_num, lambda_den):
    # The hexagon area is d^2*sqrt(3)/2. Thin to the rational mean mu.
    assert lambda_num > 0 and lambda_den > 0
    first = 361 * lambda_num * _MASS_SCALE
    second = 1250 * lambda_den
    mu = isqrt(3*first*first) // second
    assert (mu*second)**2 <= 3*first*first < ((mu+1)*second)**2
    return mu


def _exp_bounds(num, den):
    """Exact scalar bracket for _PROB_SCALE * exp(-num/den), to exponent 4."""
    assert den > 0 and 0 <= num <= 4*den
    if num == 0:
        return _PROB_SCALE, _PROB_SCALE
    low = high = _SERIES_SCALE
    for j in range(30, 0, -1):
        low, high = _SERIES_SCALE-_ceildiv(high*num, j*den), _SERIES_SCALE-(low*num)//(j*den)
    ratio = _SERIES_SCALE // _PROB_SCALE
    return max(0, (low-1)//ratio), min(_PROB_SCALE, _ceildiv(high, ratio))


def _exp_counts(mu, mass, counts):
    """Bracket exponentials at rational tile fractions with integer arrays."""
    # Round the exponents outward on a fine grid before interval Horner.
    # Until the last Horner step, both endpoints are nonnegative when x<=2.
    assert 0 < mu <= 2*_MASS_SCALE and mass * (mu+_MASS_SCALE) < 2**63
    assert _MASS_SCALE % _EXP_GRID == 0 and 2*_EXP_GRID*_SERIES_SCALE < 2**63
    counts = np.asarray(counts, dtype=np.int64)
    assert np.all((0 <= counts) & (counts <= mass))
    num = counts * mu
    den = mass * (_MASS_SCALE // _EXP_GRID)
    grid_lo, grid_hi = num // den, _ceildiv(num, den)
    low = high = np.full_like(grid_lo, _SERIES_SCALE)
    for j in range(30, 0, -1):
        low, high = (
            _SERIES_SCALE - _ceildiv(high*grid_hi, j*_EXP_GRID),
            _SERIES_SCALE - (low*grid_lo)//(j*_EXP_GRID),
        )
    ratio = _SERIES_SCALE // _PROB_SCALE
    low = np.maximum(0, (low-1)//ratio)
    high = np.minimum(_PROB_SCALE, _ceildiv(high, ratio))
    return np.where(counts == 0, _PROB_SCALE, low), high


def _max_excess(h_levels, last, cap, terms):
    """Return exact maxima over h<=z<=1, in cubed probability-scale units.

    Each term consists of a breakpoint and a nonnegative coefficient
    multiplying min(z, breakpoint), with both endpoint coordinates scaled.
    """
    scale = _PROB_SCALE
    ordered = sorted(terms.items())
    cuts = [p for p, _ in ordered] + [scale]
    slope = (last-cap)*scale + sum(weight for _, weight in ordered)
    intercept = 0
    slopes = []
    intercepts = []
    values = []
    for cut, weight in ordered + [(scale, 0)]:
        slopes.append(slope)
        intercepts.append(intercept)
        values.append(slope*cut+intercept)
        slope -= weight
        intercept += cut*weight
    for i in range(len(values)-2, -1, -1):
        values[i] = max(values[i], values[i+1])
    result = []
    for h in h_levels:
        i = bisect_left(cuts, h)
        result.append(max(h*slopes[i]+intercepts[i], values[i]))
    return result


def _outgoing_scores(histogram, k, h_levels, exp_hi, mu, mass):
    scale = _PROB_SCALE
    active = np.flatnonzero(histogram)
    vertices = exp_hi[active]
    prefix = np.cumsum(histogram[active], dtype=np.int64)[:-1]
    low, _ = _exp_counts(mu, mass, prefix)
    _, tail_hi = _exp_counts(mu, mass, mass-prefix)
    terms = {}
    for previous, current, cutoff, tail in zip(vertices[:-1], vertices[1:], scale-low, tail_hi):
        # Subsequent affine products are larger than int64. Promote first.
        weight = (int(previous)-int(current)) * int(tail)
        cut = int(cutoff)
        assert weight >= 0 and 0 <= cut <= scale
        terms[cut] = terms.get(cut, 0) + weight
    maxima = _max_excess(h_levels, int(vertices[-1]), scale//(1 << k), terms)
    return np.array([(-v*_SIGNED_SCALE)//(scale**3) for v in maxima], dtype=np.int64)


def _gain_and_empty(mu, mass, signed, histogram):
    """Lower gain and upper probability of having no nonnegative tile."""
    relevant = histogram > 0
    values, indices = np.unique(np.maximum(0, signed[relevant]), return_inverse=True)
    counts = np.zeros(len(values), dtype=np.int64)
    np.add.at(counts, indices, histogram[relevant])
    upper_tail = np.cumsum(counts[::-1], dtype=np.int64)[::-1]
    _, empty_hi = _exp_counts(mu, mass, upper_tail)
    widths = np.diff(np.concatenate(([0], values)))
    gain = int(np.sum(widths * (_PROB_SCALE-empty_hi), dtype=np.int64))
    negative_count = mass-int(histogram[signed >= 0].sum())
    _, empty_nonnegative_hi = _exp_bounds(mu*(mass-negative_count), _MASS_SCALE*mass)
    return gain, empty_nonnegative_hi


def _loss_suffix(mu, mass, deficit, absence, empty_lo):
    scale = _PROB_SCALE
    v_hi = _ceildiv(deficit*absence, scale)
    histogram = np.bincount(v_hi, minlength=1)
    histogram[0] += mass-len(deficit)
    levels = np.flatnonzero(histogram)
    if len(levels) == 1 and levels[0] == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
    counts = histogram[levels]
    prefix = np.cumsum(counts, dtype=np.int64)-counts
    _, empty_prefix_hi = _exp_counts(mu, mass, prefix)
    tails = empty_prefix_hi-empty_lo
    assert int(tails.min()) >= 0 and int(tails.max()) <= scale
    widths = np.diff(np.concatenate(([0], levels)))
    suffix = np.concatenate((np.cumsum((widths*tails)[::-1], dtype=np.int64)[::-1], [0]))
    return levels, tails, suffix


def _history_margin(gain, empty_nonnegative, empty_fail_lo, loss, f, p0_num, p0_den):
    """Return the best exact margin on the fixed 20-point alpha grid."""
    scale = _PROB_SCALE
    levels, tails, suffix = loss
    best = None
    best_alpha = 0
    denominator = 20*scale*p0_den**(3-f)
    for alpha in range(20):
        offset = (alpha*gain*empty_fail_lo)//(20*scale*empty_nonnegative)
        i = int(np.searchsorted(levels, offset, side="right"))
        remainder = 0 if i == len(levels) else (int(levels[i])-offset)*int(tails[i])+int(suffix[i+1])
        margin = (20-alpha)*gain*empty_fail_lo*p0_num**(3-f)-remainder*denominator
        if best is None or margin > best:
            best, best_alpha = margin, alpha
    return Fraction(best_alpha, 20), Fraction(best, denominator*_SIGNED_SCALE*scale)


def signed_margins(lambda_num=399, lambda_den=200, n=640, p0_num=419, p0_den=1000):
    """Seed margin and the 5 by 9 signed-history comparison margins."""
    assert 0 < p0_num < p0_den and (_PROB_SCALE*p0_num) % p0_den == 0
    # The neighboring center tiles are joined, and each full hexagon is a clique.
    assert 57*n+38 < 75*n and 4*361 < 3*625
    mass = 6*n*n
    assert 3*mass*_SCORE_SCALE < 2**63 and _SIGNED_SCALE*_PROB_SCALE < 2**63
    mu = _poisson_mass(lambda_num, lambda_den)
    empty_lo, empty_hi = _exp_bounds(mu, _MASS_SCALE)
    seed_lo = Fraction(_PROB_SCALE-empty_hi, _PROB_SCALE)
    assert Fraction(p0_num, p0_den) <= seed_lo

    counts = _coverage_arrays(n)
    a0, a1, _, _, _, a5 = counts
    raw_scores = (a0, a0+a1, a1+a5, a0+a1+a5)
    histograms = tuple(np.bincount(a*_SCORE_SCALE//mass, minlength=k*_SCORE_SCALE+1)
                       for a, k in zip(raw_scores, _DIRECTIONS))
    del raw_scores
    assert all(int(histogram.sum()) == mass for histogram in histograms)
    exp_hi = np.array([_exp_bounds(mu*i, _MASS_SCALE*_SCORE_SCALE)[1]
                       for i in range(3*_SCORE_SCALE+1)], dtype=np.int64)
    exp_hi = np.minimum.accumulate(exp_hi)
    h_levels = list(map(int, _PROB_SCALE-exp_hi[:_SCORE_SCALE+1]))
    p0 = _PROB_SCALE*p0_num//p0_den
    signed = [np.asarray([(h-p0)*_SIGNED_SCALE//_PROB_SCALE for h in h_levels], dtype=np.int64)]
    signed += [_outgoing_scores(histogram, k, h_levels, exp_hi, mu, mass)
               for histogram, k in zip(histograms, _DIRECTIONS)]
    assert all(int(s.min()) >= -_SIGNED_SCALE and int(s.max()) <= _SIGNED_SCALE for s in signed)
    gains = [_gain_and_empty(mu, mass, s, histograms[0]) for s in signed]

    a0_bins = a0*_SCORE_SCALE//mass
    is_negative, deficits = [], []
    for scores in signed:
        tile_score = scores[a0_bins]
        negative = tile_score < 0
        is_negative.append(negative)
        deficits.append(-tile_score[negative])
    del tile_score
    results = [[] for _ in signed]
    for pattern in _FAILED:
        f = len(pattern)
        empty_fail_lo, _ = _exp_bounds(f*mu, _MASS_SCALE)
        if pattern:
            covered = sum(counts[j] for j in pattern)
            absence = exp_hi[covered*_SCORE_SCALE//mass]
        else:
            absence = np.broadcast_to(exp_hi[0], (mass,))
        for output, (gain, empty_nonnegative), deficit, negative in zip(results, gains, deficits, is_negative):
            loss = _loss_suffix(mu, mass, deficit, absence[negative], empty_lo)
            output.append(_history_margin(gain, empty_nonnegative, empty_fail_lo, loss, f, p0_num, p0_den))
    return seed_lo-Fraction(1, 2), tuple(tuple(row) for row in results)


def signed_upper_bound(lambda_num=399, lambda_den=200, n=640, p0_num=419, p0_den=1000):
    """Verify all signed tests and return the exact upper intensity."""
    if not __debug__:
        raise RuntimeError("Assertions must be enabled for verification.")
    seed_margin, rows = signed_margins(lambda_num, lambda_den, n, p0_num, p0_den)
    assert len(rows) == len(_SIGNED_TESTS) == 5
    assert len(_FAILED) == 9 and all(len(row) == len(_FAILED) for row in rows)
    print(f"Upper witness seed margin {seed_margin}", file=sys.stderr)
    assert seed_margin > 0, ("seed", seed_margin)
    for test, row in zip(_SIGNED_TESTS, rows):
        index = min(range(len(row)), key=lambda i: row[i][1])
        alpha, margin = row[index]
        failed = _FAILED[index]
        print(f"Upper witness {test} minimum margin {margin} (failed {failed}, alpha {alpha})", file=sys.stderr)
        assert margin > 0, ("signed test", test, "failed neighbors", failed, margin)
    return Fraction(lambda_num, lambda_den)


if __name__ == "__main__":
    lo = lower_bound()
    gc.collect()
    hi = signed_upper_bound()
    print(json.dumps({"interval": [str(lo), str(hi)]}, separators=(",", ":")))
