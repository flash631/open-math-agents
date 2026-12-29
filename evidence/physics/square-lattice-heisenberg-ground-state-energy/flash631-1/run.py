#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two rational bounds for the spin-1/2 square-lattice Heisenberg energy per site.

Adapted under Apache-2.0 from lefttosolve2/open-math-agents.
* PR #370662, bcce32074d783195c075a019cf67fd49b7a73249, for Gram forms,
  Pauli algebra and the initial factors. Also credits #344543, #291661, #294590,
  #287251, #285614 and #277352. This version stores new factors
  with reflection sectors, uses smoothed conjugate gradients and applies
  sign and anticommutation bounds to the residuals.
* PR #405049, a8cf241cb64a7e28eeabb337369898634607a28f, Section 9, for
  the strip proposal and fixed-point verifier, following #378870, #378515,
  #375259 and Misaki. This version works with symmetric strip matrices,
  different rational gates, two completion outputs, reflection parity
  blocks and a new Frobenius-norm error calculation.

See README.md for the derivation and the provenance of the numerical data.
Every floating candidate is checked after conversion to integer arrays.
"""

import gc
import json
import lzma
import math
import os
import struct
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations
from math import isqrt

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

# Lower bound. The numerical data are at the end of the file.


def check(ok):
    if not ok:
        raise ArithmeticError("lower certificate check failed")


def lower_log(*args):
    print(*args, file=sys.stderr, flush=True)


def small(a, limit):
    check(a.min() >= -limit and a.max() <= limit)


def polynomials(k):
    axes = (
        [(3,)],
        [()],
        [(1, 2), (2, 1)],
        [(1, 1), (2, 2), (3, 3)],
        [(1, 2), (2, 1)],
        list(permutations((1, 2, 3))),
        [(3, 1, 1), (3, 2, 2), (3, 3, 3)],
    )[k]
    for a in axes:
        inversions = sum(i > j for i, j in combinations(a, 2))
        yield a, (-1) ** inversions if k in (2, 5) else 1


def pairings(s):
    if not s:
        yield ()
    else:
        for j in range(1, len(s)):
            for r in pairings(s[1:j] + s[j + 1 :]):
                yield ((s[0], s[j]),) + r


def expand(result, a, b, phase, weight):
    d = dict(a)
    for j, z in b:
        p = d.get(j, 0)
        if p and p != z:
            phase += 1 if z - p in (1, -2) else -1
        d[j] = p ^ z
    if phase % 2:
        return
    groups = [sorted(j for j in d if d[j] == p) for p in (1, 2, 3)]
    check(all(len(g) % 2 == 0 for g in groups))
    for x in pairings(groups[0]):
        for y in pairings(groups[1]):
            for z in pairings(groups[2]):
                result[tuple(sorted(x + y + z))] += weight * (-1 if (phase // 2) % 2 else 1)


@lru_cache(None)
def product_table(k, l, overlap):
    result = Counter()
    for a, c in polynomials(k):
        for b, d in polynomials(l):
            joints = [(overlap >> (2 * j)) & 3 for j in range(len(b))]
            sites = [i - 1 if i else len(a) + j for j, i in enumerate(joints)]
            expand(result, enumerate(a), zip(sites, b), len(b) % 2 - len(a) % 2, c * d)
    return [(tuple(i for pair in pairs for i in pair), v) for pairs, v in result.items() if v]


def transforms(w):
    cell = np.arange(w * w, dtype=np.int64)
    x, y = divmod(cell, w)
    for h in range(8):
        u = w - 1 - x if h & 1 else x
        v = w - 1 - y if h & 2 else y
        yield (v * w + u if h & 4 else u * w + v)


def matching_key(s, maps):
    # A sorted list of up to three pairs, each packed as two ten-bit sites.
    # Sites use stride 44. Subtract the least site before packing.
    if not len(s):
        return 0
    best = None
    off = sum(1 << (10 * i) for i in range(len(s)))
    for table in maps:
        p = [table[j] for j in s]
        pairs = [(np.minimum(a, b) << 10) + np.maximum(a, b) for a, b in zip(p[::2], p[1::2])]
        if len(pairs) >= 2:
            a, b = pairs[:2]
            pairs[:2] = [np.minimum(a, b), np.maximum(a, b)]
        if len(pairs) == 3:
            a, b, c = pairs
            pairs = [
                np.minimum(a, c),
                np.maximum(a, np.minimum(b, c)),
                np.maximum(b, c),
            ]
        z = sum(v << (20 * i) for i, v in enumerate(reversed(pairs)))
        z -= (pairs[0] >> 10) * off
        best = z if best is None else np.minimum(z, best)
    return best


def basis(w, params):
    rad, pr, tr, rc, extended = params
    check(extended == 1)

    def radius(i):
        x, y = divmod(i, w)
        return (2 * x - w + 1) ** 2 + (2 * y - w + 1) ** 2

    def distance(i, j):
        return (i // w - j // w) ** 2 + (i % w - j % w) ** 2

    p = [i for i in range(w * w) if radius(i) <= rad]
    v, s, q = [(0, i) for i in p], [(1,)], []
    for i, j in combinations(p, 2):
        r = max(radius(i), radius(j))
        d = distance(i, j)
        if d > pr:
            continue
        cut = 1 if r > 85 else 2 if r > 64 else 10 if r > 52 else pr
        tensor = d <= 5 and r <= 40
        if tensor:
            q.append((4, i, j))
        if d <= cut and r <= 226:
            v.append((2, i, j))
            if r <= 116:
                s.append((3, i, j))
    for a in combinations([i for i in p if radius(i) <= rc], 3):
        r = max(map(radius, a))
        ds = [distance(*e) for e in combinations(a, 2)]
        if max(ds) > tr or sum(ds) > (12 if r <= 16 else 10 if r <= 20 else 8 if r <= 32 else 6):
            continue
        s.append((5, *a))
        for i in a:
            v.append((6, i, *[j for j in a if j != i]))
    return v, s, q


def sectors(g, w):
    index = {a: i for i, a in enumerate(g)}
    maps, signs = [], []
    for h in transforms(w):
        m, sign = [], []
        for k, *p in g:
            a = [int(h[i]) for i in p]
            sign.append((-1) ** sum(i > j for i, j in combinations(a, 2)) if k in (2, 5) else 1)
            m.append(index[(k, a[0], *sorted(a[1:])) if k == 6 else (k, *sorted(a))])
        maps.append(m)
        signs.append(sign)
    maps = np.array(maps)
    for label in (0, 4, 3, 7, 1):
        n = 4 if label == 1 else 8
        u = maps[:n]
        z = np.array([(-1) ** (label & i).bit_count() for i in range(n)])[:, None] * signs[:n]
        ids = (u[0] == u.min(0)) & (((u == u[0]) * z).sum(0) > 0)
        yield u[:, ids], z[:, ids]


def stationarity(totals, triples, multipliers):
    # <[sum ZZ + XX + YY, i XYZ]> / 2 = 0.
    w = 22
    maps = [(v // w) * 44 + v % w for v in transforms(w)]
    for a, c in zip(triples, multipliers):
        check(len(a) == 3 and all(len(p) == 2 and all(type(v) is int for v in p) for p in a))
        points = [tuple(p) for p in a]
        x0, y0 = map(min, zip(*points))
        points = [(x - x0 + 1, y - y0 + 1) for x, y in points]
        check(len(set(points)) == 3 and all(1 <= x <= 20 and 1 <= y <= 20 for x, y in points))

        def site(x, y):
            return x * w + y

        b = [(site(*p), z) for p, z in zip(points, (1, 2, 3))]
        result = Counter()
        for x, y in points:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                u, v = x + dx, y + dy
                if (u, v) in points and (dx, dy) < (0, 0):
                    continue
                for z in (1, 2, 3):
                    expand(result, [(site(x, y), z), (site(u, v), z)], b, 1, c)
        for pairs, t in result.items():
            key = matching_key([i for e in pairs for i in e], maps)
            totals[int(key)] += t


def pencils():
    """The ten ordinary square forms, then the forms across a bond reflection.

    The reflected region is columns x0..10 and rows y0..y1 of the 22 by 22
    patch; the mirror is the line between columns 10 and 11.  The odd form of
    the first word list also gets the single-spin words i Z_a for every site a
    of the left half with (2x-21)^2 + (2y-21)^2 <= SINGLES."""
    w = 22
    x0, y0, y1 = REGION
    check(1 <= x0 <= 10 and 1 <= y0 <= y1 <= 20)
    groups = basis(w, [490, 20, 9, 40, 1])
    for g in groups[:2]:
        for m, s in sectors(g, w):
            yield g, m[0], m, s
    for k, group in enumerate(groups):
        for parity in (0, 1):
            left = [
                p
                for p in group
                if (len(p) - 1) % 2 == parity
                and all(x0 <= i // w < 11 and y0 <= i % w <= y1 for i in p[1:])
            ]
            if k == 0 and parity == 1 and SINGLES:
                have = set(left)
                left = [
                    (0, i)
                    for i in range(w * w)
                    if i // w <= 10
                    and (2 * (i // w) - 21) ** 2 + (2 * (i % w) - 21) ** 2 <= SINGLES
                    and (0, i) not in have
                ] + left
            n = len(left)
            if not n:
                continue
            reflected = [(p[0], *((21 - i // w) * w + i % w for i in p[1:])) for p in left]
            # Keep the word order, including the alternating signs in
            # X Y - Y X and in the scalar triple product.
            yield (
                left + reflected,
                np.arange(n),
                np.arange(n, 2 * n)[None, :],
                np.full((1, n), 4 * (-1) ** parity, dtype=np.int64),
            )


def coefficients(g, source, targets, signs):
    # Sparse map from the upper triangle of ONE Gram matrix to the
    # coefficients in the invariant moment basis.
    maps = [(p // 22) * 44 + p % 22 for p in transforms(22)]
    kinds = np.array([a[0] for a in g])
    points = np.array([tuple(a[1:]) + (-1,) * (4 - len(a)) for a in g], np.int32)
    keys, cols, values = [], [], []
    for k in np.unique(kinds[source]):
        ii = np.flatnonzero(kinds[source] == k)
        u = len(g[source[ii[0]]]) - 1
        for l in np.unique(kinds[source]):
            jj = np.flatnonzero(kinds[source] == l)
            v = len(g[source[jj[0]]]) - 1
            x, y = np.nonzero(ii[:, None] <= jj[None, :])
            if not len(x):
                continue
            i, j = ii[x], jj[y]
            check(len(source) <= 700 and len(targets) <= 8)
            slot = (j * (j + 1) // 2 + i).astype(np.int32)
            for target, sgn in zip(targets, signs, strict=True):
                check(np.all(kinds[target[j]] == l))
                a = points[source[i], :u]
                b = points[target[j], :v]
                sig = np.zeros(len(i), np.int32)
                for r in range(u):
                    for t in range(v):
                        sig += (a[:, r] == b[:, t]) * ((1 + r) << (2 * t))
                for code in np.unique(sig):
                    ix = np.flatnonzero(sig == code)
                    p = [*a[ix].T, *b[ix].T]
                    loc = slot[ix]
                    factor = sgn[j[ix]] * (1 + (i[ix] != j[ix]))
                    small(factor, 8)
                    for keep, c in product_table(k, l, int(code)):
                        check(abs(c) <= 1024)
                        key = matching_key([p[t] for t in keep], maps)
                        keys.append(np.broadcast_to(key, loc.shape))
                        cols.append(loc)
                        values.append((c * factor).astype(np.int32))
    key, col, val = map(np.concatenate, (keys, cols, values))
    # Exact integer addition even in the largest sector.
    check(len(val) < 10**8)
    order = np.lexsort((col, key))
    key, col = key[order], col[order]
    start = np.r_[0, np.flatnonzero((key[1:] != key[:-1]) | (col[1:] != col[:-1])) + 1]
    val = np.add.reduceat(val[order], start, dtype=np.int64)
    use = val != 0
    return key[start[use]], col[start[use]], val[use]


# ---------------------------------------------------------------------------
# Periodic double-commutator forms.  For the normalized ground projector of
# the torus (L a multiple of 24) and any operator V, <[V^dag,[K,V]]> =
# <V^dag (K-E0) V> + <V (K-E0) V^dag> >= 0, with K = 4H.  For
# V = sum_x w(q.x mod n) O(x) with an integer wave w of period n | L and a
# Hermitian local O this is L^2/n times a finite integer combination of local
# moments.  Pauli polynomials are dicts {word: (re, im)} with Python integers;
# a word is a sorted tuple of ((x, y), letter), letters 1, 2, 3 = X, Y, Z.
# ---------------------------------------------------------------------------


def _mul1(a, b):
    if a == b:
        return 0, 0
    return (1 if (a, b) in ((1, 2), (2, 3), (3, 1)) else 3), a ^ b


def _cmul(u, v):
    return (u[0] * v[0] - u[1] * v[1], u[0] * v[1] + u[1] * v[0])


_IPOW = ((1, 0), (0, 1), (-1, 0), (0, -1))


def pmul(A, B):
    out = defaultdict(lambda: (0, 0))
    for pa, ca in A.items():
        for pb, cb in B.items():
            d = dict(pa)
            ph = 0
            for s, l in pb:
                a = d.get(s, 0)
                if a:
                    p, c = _mul1(a, l)
                    ph += p
                    if c:
                        d[s] = c
                    else:
                        del d[s]
                else:
                    d[s] = l
            c = _cmul(_cmul(ca, cb), _IPOW[ph % 4])
            k = tuple(sorted(d.items()))
            o = out[k]
            out[k] = (o[0] + c[0], o[1] + c[1])
    return {k: v for k, v in out.items() if v != (0, 0)}


def padd(A, B, s=1):
    out = dict(A)
    for k, v in B.items():
        o = out.get(k, (0, 0))
        out[k] = (o[0] + s * v[0], o[1] + s * v[1])
    return {k: v for k, v in out.items() if v != (0, 0)}


def pcomm(A, B):
    return padd(pmul(A, B), pmul(B, A), -1)


def word(*sl):
    return tuple(sorted(sl))


def bond(a, b):
    return {word((a, l), (b, l)): (1, 0) for l in (1, 2, 3)}


def support(A):
    return {s for p in A for s, _ in p}


def hamiltonian_near(sites):
    # The bonds sigma_a . sigma_b touching the given sites; the other bonds
    # of K commute with an operator supported on them.
    bonds = set()
    for x, y in sites:
        for e in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            bonds.add(tuple(sorted(((x, y), (x + e[0], y + e[1])))))
    K = {}
    for a, b in sorted(bonds):
        K = padd(K, bond(a, b))
    return K


def displacements(r2):
    out = [
        (dx, dy)
        for dx in range(0, 4)
        for dy in range(-3, 4)
        if (dx, dy) > (0, 0) and dx * dx + dy * dy <= r2
    ]
    return sorted(out, key=lambda u: (u[0] ** 2 + u[1] ** 2, u))


# round(4096 cos(15 j degrees)), j = 0..6: integer cosine and sine waves for
# periods 12 and 24. Any integer wave gives a valid form.
_Q = (4096, 3956, 3547, 2896, 2048, 1060, 0)


def _cos24(j):
    j %= 24
    if j <= 6:
        return _Q[j]
    if j <= 12:
        return -_Q[12 - j]
    if j <= 18:
        return -_Q[j - 12]
    return _Q[24 - j]


def waves(n):
    m = 24 // n
    return (
        tuple(_cos24(m * j) for j in range(n)),
        tuple(_cos24(m * j - 6) for j in range(n)),
    )


def energy_form(T, q, n):
    """Lower-triangle coefficients of the form on V_{a,al} = sum_x w_al(q.x) O_a(x):
    entry (a al, b be) = sum_d C_{al be}(q.d) (T_ab(d) + T_ba(-d)) with the wave
    correlation C_{al be}(h) = sum_j w_al(j+h) w_be(j) (n/L^2 times twice the
    symmetric part of <[V^dag,[K,V]]>); off-diagonal values are doubled."""
    ws = waves(n)
    m, nw = len(T), len(ws)
    C = [
        [[sum(wa[(j + h) % n] * wb[j] for j in range(n)) for h in range(n)] for wb in ws]
        for wa in ws
    ]
    keys, slots, vals = [], [], []
    N = m * nw
    for J in range(N):
        b, be = J % m, J // m
        for I in range(J + 1):
            a, al = I % m, I // m
            acc = Counter()
            for d, e in T[a][b].items():
                c = C[al][be][(q[0] * d[0] + q[1] * d[1]) % n]
                for k, v in e.items():
                    acc[k] += c * v
            for d, e in T[b][a].items():
                c = C[al][be][(-(q[0] * d[0] + q[1] * d[1])) % n]
                for k, v in e.items():
                    acc[k] += c * v
            for k, v in acc.items():
                if v:
                    keys.append(k)
                    slots.append(J * (J + 1) // 2 + I)
                    vals.append(v * (1 + (I != J)))
    check(all(type(v) is int and abs(v) <= 1 << 40 for v in vals))
    vals = np.array(vals, dtype=np.int64)
    return (np.array(keys, dtype=np.int64), np.array(slots, dtype=np.int64), vals), N


def make_map(triples):
    blocks, offsets, coords = [], [0], []
    for pencil in pencils():
        n = len(pencil[1])
        blocks.append(coefficients(*pencil))
        coords.append(np.tril_indices(n))
        offsets.append(offsets[-1] + n * (n + 1) // 2)
    T = kernel([bond((0, 0), u) for u in displacements(13)])
    for q0, q1, n in MOMENTA:
        check(24 % n == 0 and math.gcd(q0, q1, n) == 1)
        block, N = energy_form(T, (q0, q1), n)
        blocks.append(block)
        coords.append(np.tril_indices(N))
        offsets.append(offsets[-1] + N * (N + 1) // 2)
    rows = []
    for t, triple in enumerate(triples):
        cnt = Counter()
        stationarity(cnt, [triple], [1])
        rows.extend((k, t, v) for k, v in cnt.items() if v)
    blocks.append(tuple(np.array(z, np.int64) for z in zip(*rows)))
    labels = np.unique(np.concatenate([a for a, b, c in blocks]))
    check(tuple(labels[:2]) == (0, 1))
    row = np.concatenate([np.searchsorted(labels, a) for a, b, c in blocks])
    col = np.concatenate(
        [b.astype(np.int64) + off for (a, b, c), off in zip(blocks, offsets, strict=True)]
    )
    coeff = np.concatenate([c for a, b, c in blocks])
    lower_log(
        "form dimensions",
        [int(j[-1]) + 1 for j, i in coords],
        "moments",
        len(labels),
        "entries",
        len(coeff),
    )
    return (row, col, coeff), coords, offsets, labels


def exact_totals(sparse, coords, z, lam, count):
    # Exact Python integers.  Block k is rounded to the grid 2^-g_k with
    # g_k = 52 - e_k, max|Z_k| < 2^e_k; everything is brought to the common
    # denominator 2^(2G), G = max g_k.  The grid is a choice of rational
    # witness, and no error of the trial floating solution enters the result.
    gs = []
    for w in z:
        check(np.isfinite(w).all() and 0 < np.max(abs(w)) < 1)
        gs.append(52 - math.frexp(float(np.max(abs(w))))[1])
    G = max(gs)
    terms = []
    for w, g, (j, i) in zip(z, gs, coords, strict=True):
        a = np.rint(np.ldexp(w, g)).astype(np.int64).astype(object)
        terms.append((a.T @ a)[j, i] * (1 << (2 * (G - g))))
    check(np.isfinite(lam).all() and np.max(abs(lam)) < 1)
    terms.append(np.array([round(math.ldexp(float(x), 2 * G)) for x in lam], object))
    packed = np.concatenate(terms)
    row, col, coeff = sparse
    totals = np.zeros(count, object)
    for i in range(0, len(row), 250000):
        r = slice(i, i + 250000)
        np.add.at(totals, row[r], packed[col[r]] * coeff[r].astype(object))
    check(all(type(x) is int for x in totals))
    return totals


TRIAL_SCALE = 0.75
REPAIR_SCHEDULE = [(0.0003, 245), (0.0002, 230), (5e-05, 220)]


def read_seed():
    """Unpack 10 ordinary factors, 5 pairs of reflection sectors and 5 wave factors."""
    header, raw = lzma.decompress(upper_decode92(b"".join(SEED.split()))).split(b"\n", 1)
    shapes, triples, mult = json.loads(header)
    check(len(shapes) == 25 and len(triples) == len(mult))
    b = np.frombuffer(raw, np.uint8).astype(np.int64)
    last = b < 128
    check(len(b) and last[-1])
    start = np.r_[0, np.flatnonzero(last)[:-1] + 1]
    pos = np.arange(len(b)) - np.repeat(start, np.diff(np.r_[start, len(b)]))
    check(pos.max() < 9)
    u = np.add.reduceat((b & 127) << (7 * pos), start)
    q = (u >> 1) ^ -(u & 1)
    check(len(q) == sum(r * n for r, n in shapes))
    blocks, at = [], 0
    for k, (rows, cols) in enumerate(shapes):
        w = q[at : at + rows * cols].reshape(rows, cols)
        blocks.append(TRIAL_SCALE * np.ldexp(w, -16 if k < 20 else -42))
        at += w.size

    # Reflect y about 10.5 on the left half. The two sectors are stored
    # separately. Reconstruct full factors so no symmetry is assumed later.
    z = blocks[:10]
    for k, (g, src, _, _) in enumerate(list(pencils())[10:]):
        index = {g[i]: i for i in src}
        image, signs = [], []
        for kind, *p in g[: len(src)]:
            a = [22 * (i // 22) + 21 - i % 22 for i in p]
            rev = sum(i > j for i, j in combinations(a, 2))
            signs.append((-1) ** rev if kind in (2, 5) else 1)
            word = (kind, a[0], *sorted(a[1:])) if kind == 6 else (kind, *sorted(a))
            image.append(index[word])
        u, b = np.array(image), np.array(signs)
        E = np.eye(len(src))
        pair = []
        for t, sign in enumerate((1, -1)):
            i = src[(src < u) | ((src == u) & (sign == b))]
            basis = E[i] + (sign * b[i])[:, None] * E[u[i]]
            basis /= np.where(i == u[i], 2.0, np.sqrt(2.0))[:, None]
            pair.append(blocks[10 + 2 * k + t] @ basis)
        z.append(np.vstack(pair))
    return z + blocks[20:], triples, np.ldexp(np.array(mult, float), -56)


REGION = (7, 7, 14)
SINGLES = 490
MOMENTA = ((1, 0, 24), (1, 1, 24), (1, 1, 12), (5, 1, 24), (5, 5, 24))


def _fast_key_of(pairs, maps, cache):
    if not pairs:
        return 0
    sites = [s for pr in pairs for s in pr]
    x0 = min(s[0] for s in sites)
    y0 = min(s[1] for s in sites)
    check(len(pairs) <= 3 and len(sites) == 2 * len(pairs) and len(set(sites)) == len(sites))
    check(max(s[0] for s in sites) - x0 <= 21 and max(s[1] for s in sites) - y0 <= 21)
    ps = []
    for a, b in pairs:
        u = (a[0] - x0) * 22 + (a[1] - y0)
        v = (b[0] - x0) * 22 + (b[1] - y0)
        ps.append((u, v) if u <= v else (v, u))
    ps.sort()
    ck = tuple(ps)
    got = cache.get(ck)
    if got is not None:
        return got
    flat = [x for pr in ps for x in pr]
    n = len(flat)
    off = sum(1 << (10 * i) for i in range(n))
    best = None
    for m in maps:
        if n == 2:
            a, b = m[flat[0]], m[flat[1]]
            z = ((a << 10) + b if a <= b else (b << 10) + a) - (a if a <= b else b) * off
        elif n == 4:
            a, b = m[flat[0]], m[flat[1]]
            p0 = (a << 10) + b if a <= b else (b << 10) + a
            a, b = m[flat[2]], m[flat[3]]
            p1 = (a << 10) + b if a <= b else (b << 10) + a
            if p0 > p1:
                p0, p1 = p1, p0
            z = (p0 << 20) + p1 - (p0 >> 10) * off
        else:
            a, b = m[flat[0]], m[flat[1]]
            p0 = (a << 10) + b if a <= b else (b << 10) + a
            a, b = m[flat[2]], m[flat[3]]
            p1 = (a << 10) + b if a <= b else (b << 10) + a
            a, b = m[flat[4]], m[flat[5]]
            p2 = (a << 10) + b if a <= b else (b << 10) + a
            if p0 > p1:
                p0, p1 = p1, p0
            if p1 > p2:
                p1, p2 = p2, p1
            if p0 > p1:
                p0, p1 = p1, p0
            z = (p0 << 40) + (p1 << 20) + p2 - (p0 >> 10) * off
        if best is None or z < best:
            best = z
    cache[ck] = best
    return best


def kernel(ops):
    maps = [tuple(int(v) for v in (m // 22) * 44 + m % 22) for m in transforms(22)]
    key_cache = {}
    m = len(ops)
    T = [[{} for _ in range(m)] for _ in range(m)]
    Cbs = [pcomm(hamiltonian_near(support(Ob)), Ob) for Ob in ops]
    Cbs_supp = [support(Cb) for Cb in Cbs]
    O_supp = [support(O) for O in ops]
    for b in range(m):
        Cb_items = list(Cbs[b].items())
        sb = Cbs_supp[b]
        for a in range(m):
            Oa_items = list(ops[a].items())
            sa = O_supp[a]
            ds = sorted({(u[0] - v[0], u[1] - v[1]) for u in sb for v in sa})
            for dx, dy in ds:
                acc = Counter()
                for pa, ca in Oa_items:
                    da_dict = {(s[0] + dx, s[1] + dy): l for s, l in pa}
                    for pb, cb in Cb_items:
                        shared = False
                        for s, l in pb:
                            if s in da_dict:
                                shared = True
                                break
                        if not shared:
                            continue
                        ac = sum(1 for s, l in pb if s in da_dict and da_dict[s] != l)
                        if not (ac & 1):
                            continue
                        d_m = dict(da_dict)
                        ph = 0
                        for s, l in pb:
                            x = d_m.get(s, 0)
                            if x:
                                pp, cc = _mul1(x, l)
                                ph += pp
                                if cc:
                                    d_m[s] = cc
                                else:
                                    del d_m[s]
                            else:
                                d_m[s] = l
                        c1 = c2 = c3 = 0
                        for l in d_m.values():
                            if l == 1:
                                c1 += 1
                            elif l == 2:
                                c2 += 1
                            else:
                                c3 += 1
                        # Time reversal removes odd total degree. For even total
                        # degree, spin half-turns remove mixed letter parity.
                        if (c1 | c2 | c3) & 1:
                            continue
                        re_val = 2 * ca[0] * cb[1] * (-1 if (ph & 3) == 1 else 1)
                        acc[tuple(sorted(d_m.items()))] += re_val
                if not acc:
                    continue
                out = Counter()
                for k_word, cv in acc.items():
                    if not cv:
                        continue
                    g1 = []
                    g2 = []
                    g3 = []
                    for s, l in k_word:
                        if l == 1:
                            g1.append(s)
                        elif l == 2:
                            g2.append(s)
                        else:
                            g3.append(s)
                    for x in pairings(g1):
                        for y in pairings(g2):
                            for z in pairings(g3):
                                out[_fast_key_of(x + y + z, maps, key_cache)] += cv
                e = {k: v for k, v in out.items() if v}
                if e:
                    T[a][b][(dx, dy)] = e
    return T


def correct(sparse, coords, offsets, factors, multipliers, count):
    """Repair the floating proposal by smoothed Gauss-Newton steps."""
    scales = [1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 0, 1, 1, 1, 1, 17, 17, 16, 16, 16]
    check(len(scales) == len(factors) == len(coords))
    row, col, coeff = sparse
    width = offsets[-1] + len(multipliers)
    powers = np.ldexp(1.0, -2 * np.array(scales + [0]))
    values = coeff * np.repeat(powers, np.diff([*offsets, width]))[col]
    reduce = np.add.reduceat

    def group(key, index, entries):
        order = np.argsort(key, kind="stable")
        keys = key[order]
        start = np.r_[0, 1 + np.flatnonzero(keys[1:] != keys[:-1])]
        return index[order].astype(np.int32), entries[order], keys[start], start

    r_col, r_val, _, r_start = group(row, col, values)
    c_row, c_val, c_used, c_start = group(col, row, values)
    del values
    check(len(r_start) == count)  # Every moment has entries.

    def forward(packed):
        terms = packed[r_col]
        terms *= r_val
        return reduce(terms, r_start)

    z = [np.ldexp(w, e) for w, e in zip(factors, scales)]
    lam = multipliers
    for ridge, steps in REPAIR_SCHEDULE:
        packed = [(w.T @ w)[j, i] for w, (j, i) in zip(z, coords)]
        totals = forward(np.concatenate(packed + [lam]))
        lift = [np.linalg.solve(w @ w.T + ridge * np.eye(len(w)), w) for w in z]
        size = []
        for w, a, (j, i) in zip(z, lift, coords):
            d = (w * a).sum(0)
            size.append((d[j] + d[i]) * (1 + (j == i)))
        size = np.concatenate(size + [np.ones(len(lam))])
        diag = reduce(r_val**2 * size[r_col], r_start)
        D = 1 / np.sqrt(np.maximum(diag, 1.0e-30))
        D[:2] = 0  # Fit the residual moments only.

        def lifted(y):
            g = np.zeros(width)
            terms = y[c_row]
            terms *= c_val
            g[c_used] = reduce(terms, c_start)
            dz = []
            for a, (j, i), s, e in zip(lift, coords, offsets, offsets[1:]):
                x = np.zeros((a.shape[1], a.shape[1]))
                x[j, i] = g[s:e]
                dz.append(a @ (x + x.T))
            return dz, g[offsets[-1] :]

        # Conjugate gradients and residual averaging both use scaled coordinates.
        res = -D * totals
        v = res.copy()
        x = np.zeros(count)
        best = np.zeros(count)
        rs = bs = res @ res
        check(np.isfinite(rs))
        for _ in range(steps):
            if rs == 0:
                break
            dz, dl = lifted(D * v)
            parts = []
            for w, d, (j, i) in zip(z, dz, coords):
                m = w.T @ d
                parts.append((m + m.T)[j, i])
            u = D * forward(np.concatenate(parts + [dl]))
            denom = u @ v
            check(np.isfinite(denom) and denom > 0)
            alpha = rs / denom
            x += alpha * v
            res -= alpha * u
            r2 = res @ res
            check(np.isfinite(bs + r2))
            v = res + (r2 / rs) * v
            rs = r2
            weight = bs / (bs + rs) if rs else 1.0
            best += weight * (x - best)
            bs *= 1 - weight
        dz, dl = lifted(D * best)
        z = [w + d for w, d in zip(z, dz)]
        lam = lam + dl
    return [np.ldexp(w, -e) for w, e in zip(z, scales)], lam


def lower_totals():
    """Return the packed moment labels and their exact integer coefficients."""
    start = time.monotonic()
    z, triples, lam = read_seed()
    sparse, coords, offsets, labels = make_map(triples)
    mapped = time.monotonic()
    lower_log(f"Lower map took {mapped - start:.2f} s")
    check(len(z) == len(coords))
    check(all(w.shape[1] == int(j[-1]) + 1 for w, (j, i) in zip(z, coords, strict=True)))
    z, lam = correct(sparse, coords, offsets, z, lam, len(labels))
    corrected = time.monotonic()
    lower_log(f"Lower correction took {corrected - mapped:.2f} s")
    totals = exact_totals(sparse, coords, z, lam, len(labels))
    lower_log(f"Lower integer contraction took {time.monotonic() - corrected:.2f} s")
    return labels, totals


def orbit_size(xy):
    """Build a set of anticommuting, symmetry-equivalent Pauli words."""
    bits = {}
    selected = []
    for ox, oy in xy:
        pts = [(x - ox, y - oy) for x, y in xy]
        for _ in range(4):
            pts = [(-y, x) for x, y in pts]
            for sign in (1, -1):
                sites = [1 << bits.setdefault((sign * x, y), len(bits)) for x, y in pts]
                pairs = tuple(a | b for a, b in zip(sites[::2], sites[1::2]))
                for a, b, c in permutations(pairs):
                    x, z = a | b, b | c
                    if all(((x & v) ^ (z & u)).bit_count() % 2 for u, v in selected):
                        selected.append((x, z))
    return len(selected)


def residual_bound(labels, totals):
    """An exact upper bound for the residual contribution to the Gram sum."""
    check(len(labels) == len(totals) and tuple(labels[:2]) == (0, 1))
    A, B = totals[:2]
    check(type(A) is int and type(B) is int and B > 0)
    # Prices below have common denominator 6 except for the six-spin term.
    n6 = Counter()
    cost = 0
    for label, coeff in zip(labels[2:], totals[2:], strict=True):
        key = int(label)
        check(key > 1)
        raw = []
        while key:
            raw.append(key & 1023)
            key >>= 10
        raw.append(0)
        check(len(raw) in (2, 4, 6) and len(set(raw)) == len(raw))
        xy = [(x, y - 22) for x, y in (divmod(a + 22, 44) for a in raw)]
        even = [(x + y + u + v) % 2 == 0 for (x, y), (u, v) in zip(xy[::2], xy[1::2])]
        if len(xy) == 2:
            cost += max(2 * coeff if even[0] else -3 * coeff, 0)
        elif len(xy) == 4:
            cost += max(-2 * coeff, (2 if any(even) else 3) * coeff)
        elif coeff >= 0:
            cost += 2 * coeff
        else:
            n6[orbit_size(xy)] -= coeff
    residual = Fraction(cost, 6)
    scale = 10**9
    for n, weight in n6.items():
        check(n >= 1)
        residual += Fraction(weight * (1 + math.isqrt(scale**2 // n)), scale)
    lower_log("Anticommuting orbit sizes", sorted(n6))
    return -Fraction(3, 2 * B) * (A + residual)


def certified_lower():
    labels, totals = lower_totals()
    bound = residual_bound(labels, totals)
    lower_log(f"Lower endpoint {float(bound):.12f}")
    return bound


# Upper bound. The verifier keeps the virtual strip matrices symmetric.


def upper_require(condition, explanation="invalid upper-bound witness"):
    if not condition:
        raise ArithmeticError(explanation)


def upper_decode92(s):
    """Radix 92. Initial symbol gives padding, then 92 digits per 75 bytes."""
    digits = {x: j for j, x in enumerate(i for i in range(33, 127) if i not in (34, 92))}
    upper_require((len(s) - 1) % 92 == 0 and digits[s[0]] < 75)
    out = bytearray()
    for i in range(1, len(s), 92):
        v = 0
        for c in s[i : i + 92]:
            v = v * 92 + digits[c]
        out.extend(v.to_bytes(75, "big"))
    return bytes(out[: len(out) - digits[s[0]]])


UPPER_OBJECT, UPPER_INT64, UPPER_INT32, UPPER_TWO, UPPER_FOUR = (
    object,
    np.int64,
    np.int32,
    range(2),
    range(4),
)
UPPER_BITS = 20
UPPER_MASK, UPPER_MASK_TWO, UPPER_TOP = (
    (1 << UPPER_BITS) - 1,
    (1 << (2 * UPPER_BITS)) - 1,
    1 << (UPPER_BITS + 1),
)
UPPER_TRUNCATION = 4 * 8192 + 1
UPPER_UNIT, UPPER_PREC, UPPER_CHUNK = 1 << (2 * UPPER_BITS), 1 << (4 * UPPER_BITS), 1280


def upper_row_bounds(M):
    return [int(a) + int(t) - abs(int(a)) for a, t in zip(np.diag(M), abs(M).sum(1))]


def upper_four_limbs(A, dt=float):
    upper_require(A.dtype == UPPER_OBJECT)
    d0, r1 = np.asarray(A & UPPER_MASK_TWO, UPPER_INT64), A >> (2 * UPPER_BITS)
    d1, top = np.asarray(r1 & UPPER_MASK, UPPER_INT64), r1 >> UPPER_BITS
    upper_require(np.max(abs(top)) < UPPER_TOP, "window matrix exceeds the signed limb range")
    return [
        (d0 & UPPER_MASK).astype(dt),
        (d0 >> UPPER_BITS).astype(dt),
        d1.astype(dt),
        top.astype(dt),
    ]


def upper_tensor_limbs(A_int):
    upper_require(np.max(abs(A_int)) <= (UPPER_UNIT << 1))
    a0, a1 = (A_int & UPPER_MASK).astype(float), (A_int >> UPPER_BITS).astype(float)
    upper_require(np.max(abs(a1)) <= UPPER_TOP)
    return [a0, a1]


def upper_limb_dot(X, Y, na, nb, sh, od=None, mk=8192):
    """Fixed-point dot with exact digit sums.
    For a four-place shift, drop the three lowest coefficients before
    flooring. The combined error is at most UPPER_TRUNCATION units.
    The Gram test for the change of basis has no nonzero dropped terms.
    """
    ia, ib = next(iter(na)), next(iter(nb))
    k = X[ia].shape[-1]
    upper_require(0 < k <= mk <= 8192 and k == Y[ib].shape[-2])
    m, n, bs = X[ia].shape[0], Y[ib].shape[1], set(nb)
    cy, ds = np.zeros((m, n), UPPER_INT64), [None] * 3
    for i in range(3 if sh == 4 else 0, sh + 3):
        ps = [(j, i - j) for j in na if (i - j) in bs]
        if not ps:
            v = cy
        elif k <= UPPER_CHUNK:
            v = sum(X[ja] @ Y[jb] for ja, jb in ps).astype(UPPER_INT64) + cy
        else:
            ac = np.zeros((m, n), UPPER_INT64)
            for s in range(0, k, UPPER_CHUNK):
                e = min(s + UPPER_CHUNK, k)
                ac += sum(X[ja][:, s:e] @ Y[jb][s:e, :] for ja, jb in ps).astype(UPPER_INT64)
            v = ac + cy
        if sh <= i < sh + 3:
            ds[i - sh] = (v & UPPER_MASK).astype(od or UPPER_INT64)
        cy = v >> UPPER_BITS
    if od is not None:
        upper_require(np.max(abs(cy)) < UPPER_TOP)
        return ds + [cy.astype(od)]
    return (
        (cy.astype(UPPER_OBJECT) << (3 * UPPER_BITS))
        + (ds[2].astype(UPPER_OBJECT) << (2 * UPPER_BITS))
        + ((ds[1] << UPPER_BITS) | ds[0]).astype(UPPER_OBJECT)
    )


def upper_normalize_limbs(ac):
    out, cy = [None] * 4, np.zeros_like(ac[0])
    for i in range(3):
        v = ac[i] + cy
        out[i], cy = (v & UPPER_MASK).astype(float), v >> UPPER_BITS
    top = ac[3] + cy
    upper_require(np.max(abs(top)) < UPPER_TOP)
    out[3] = top.astype(float)
    return out


def upper_limbs_integer(L4):
    l0, l1, l2, l3 = (x.astype(UPPER_INT64) for x in L4)
    return (
        (l3.astype(UPPER_OBJECT) << (3 * UPPER_BITS))
        + (l2.astype(UPPER_OBJECT) << (2 * UPPER_BITS))
        + ((l1 << UPPER_BITS) | l0).astype(UPPER_OBJECT)
    )


# Within-column and horizontal bond scores in the rotated spin basis.
def upper_bond_table(w):
    I, ey, p = np.eye(2, dtype=UPPER_OBJECT), lambda d: np.eye(d, dtype=UPPER_OBJECT), 1 << (w + 2)
    z, x, kr = np.diag(np.array([1, -1], UPPER_OBJECT)), I[::-1], np.kron
    inn, hor = ey(p) * 0, []
    for i in range(w):
        for t in (z, x, x @ z):
            hor.append(kr(kr(ey(2 << i), t), ey(1 << (w - i))))
            if i + 1 < w:
                inn += kr(kr(ey(2 << i), kr(t, t)), ey(1 << (w - i - 1)))
    return np.array([ey(p), inn] + hor, UPPER_OBJECT)


def upper_bit_reflection(w):
    upper_require(w == 3)
    return np.array([int(format(j, f"0{w + 2}b")[::-1], 2) for j in range(1 << (w + 2))])


def upper_reflect_tensor(B, a, s):
    # Reversal of five bits preserves the alternating charge, so the
    # virtual reflection is a diagonal sign matrix.
    return B[a] * s[:, None] * s


def upper_witness_proposal(M, q, s, w):
    """Propose a gauge and stationary weights. The verifier checks the rounded data."""
    M = M / (1 << round(np.log2(np.max(abs(M)))))
    d, a = M.shape[1], upper_bit_reflection(w)
    D = np.eye(d)
    for _ in range(500):
        E = (M @ D @ M.transpose(0, 2, 1)).sum(0)
        b = np.linalg.norm(E)
        E /= b
        if np.max(abs(E - D)) < 1e-16:
            break
        D = E
    U, r = np.eye(d), np.zeros(d)
    for k in sorted(set(q)):
        for sg in (-1, 1):
            t = np.flatnonzero((q == k) & (s == sg))
            if len(t):
                x, v = np.linalg.eigh(0.5 * (D[np.ix_(t, t)] + D[np.ix_(t, t)].T))
                U[np.ix_(t, t)], r[t] = v[:, ::-1], x[::-1]
    T = (U.T @ M @ U) / np.sqrt(b)
    T = (T + upper_reflect_tensor(T, a, s)) * 0.5
    return (T + T.transpose(0, 2, 1)) * 0.5, r / np.linalg.norm(r)


def upper_charge(k):
    return sum((-1) ** j * ((k >> j) & 1) for j in range(24))


def upper_bad_score():
    """Verify the two physical outputs of the completion using integer numerators."""
    first = np.array([2, 0, 0, 1, 0, 0, 1, 0], dtype=UPPER_OBJECT)
    both = (first, first[::-1])
    eye = np.eye(2, dtype=UPPER_OBJECT)
    z = np.diag(np.array([1, -1], dtype=UPPER_OBJECT))
    x = eye[::-1]
    score = sum(np.kron(operator, operator) for operator in (z, x, x @ z))
    internal = np.kron(score, eye) + np.kron(eye, score)
    upper_require(all(int(vector @ vector) == 6 for vector in both))
    upper_require(all(int(vector @ internal @ vector) == 24 for vector in both))
    for bit in range(3):
        flat = [
            vector.reshape(1 << (2 - bit), 2, 1 << bit).transpose(1, 0, 2).reshape(2, 4)
            for vector in both
        ]
        upper_require(np.array_equal(sum(block @ block.T for block in flat), 6 * eye))
    # Both outputs have total internal bond score 4. Their equally weighted
    # mixture has one-site density I/2 on each of the three physical sites.
    return 4


UPPER_STAGES = (
    (
        (1, 4, 98434999, 25020000, 101565001),
        (3, 6, 98439999, 24980000, 101560001),
        (0, 3, 99999879, 220000, 100000121),
        (0, 6, 399999919, -360000, 400000081),
        (1, 7, 24999999, 10000, 25000001),
        (4, 7, 99999999, 20000, 100000001),
    ),
    (
        (1, 4, 24594231, 6370000, 25405769),
        (3, 6, 393794919, 99640000, 406205081),
        (0, 3, 399998631, 1480000, 400001369),
        (0, 6, 399999639, -760000, 400000361),
        (1, 7, 399998911, 1320000, 400001089),
        (4, 7, 15999999, -8000, 16000001),
    ),
    (
        (1, 4, 3935991, 1012000, 4064009),
        (3, 6, 192348, 48125, 198277),
        (0, 3, 99989799, 2020000, 100010201),
        (0, 6, 6249919, -45000, 6250081),
        (1, 7, 99999159, 580000, 100000841),
        (4, 7, 399999831, 520000, 400000169),
    ),
    (
        (1, 4, 24420879, 7610000, 25579121),
        (3, 6, 24641199, 5990000, 25358801),
        (0, 3, 1562059, 52500, 1562941),
        (0, 6, 399975351, -6280000, 400024649),
        (1, 7, 99960399, 3980000, 100039601),
        (4, 7, 399997191, -2120000, 400002809),
    ),
    (
        (1, 4, 391397511, 117320000, 408602489),
        (3, 6, 24689751, 5570000, 25310249),
        (0, 3, 1561659, 72500, 1563341),
        (0, 6, 6247399, -255000, 6252601),
        (1, 7, 399650719, 23640000, 400349281),
        (4, 7, 390621, 2500, 390629),
    ),
    (
        (1, 4, 24110751, 9430000, 25889249),
        (3, 6, 396469359, 75160000, 403530641),
        (0, 3, 399983871, 5080000, 400016129),
        (0, 6, 99979551, -2860000, 100020449),
        (1, 7, 399648351, 23720000, 400351649),
        (4, 7, 99915319, -5820000, 100084681),
    ),
    (
        (1, 4, 390083799, 125960000, 409916201),
        (3, 6, 99586551, 12860000, 100413449),
        (0, 3, 195168, 10625, 195457),
        (0, 6, 24999639, -190000, 25000361),
        (1, 7, 399525279, 27560000, 400474721),
        (4, 7, 999991, -6000, 1000009),
    ),
    (
        (1, 4, 387376191, 142120000, 412623809),
        (3, 6, 397963671, 57080000, 402036329),
        (0, 3, 399834351, 16280000, 400165649),
        (0, 6, 99976591, -3060000, 100023409),
        (1, 7, 399758919, 19640000, 400241081),
        (4, 7, 195228, -8125, 195397),
    ),
    (
        (1, 4, 244671, 73000, 255329),
        (3, 6, 398591031, 47480000, 401408969),
        (0, 3, 99933951, 5140000, 100066049),
        (0, 6, 390429, -17500, 390821),
        (1, 7, 399937999, 9960000, 400062001),
        (4, 7, 6249991, -15000, 6250009),
    ),
    (
        (1, 4, 389430999, 130040000, 410569001),
        (3, 6, 396248031, 77480000, 403751969),
        (0, 3, 999711, 34000, 1000289),
        (0, 6, 639879, -17600, 640121),
        (1, 7, 24978391, 1470000, 25021609),
        (4, 7, 399832719, -16360000, 400167281),
    ),
    (
        (1, 4, 15720159, 4232000, 16279841),
        (3, 6, 396011991, 79880000, 403988009),
        (0, 3, 6247791, 235000, 6252209),
        (0, 6, 99961191, -3940000, 100038809),
        (1, 7, 399982311, 5320000, 400017689),
        (4, 7, 999639, -38000, 1000361),
    ),
)


def upper_compression(stage):
    """Return the exact gate and trace contraction on two-bit matrix units."""
    identity = np.eye(8, dtype=UPPER_OBJECT)
    gate, denominator = identity, 1
    for a, b, c, s, d in stage:
        upper_require(all(type(x) is int for x in (a, b, c, s, d)))
        upper_require(0 <= a < 8 and 0 <= b < 8 and a != b and d > 0)
        upper_require(c * c + s * s == d * d and upper_charge(a) == upper_charge(b))
        rotation = identity * d
        rotation[a, a] = rotation[b, b] = c
        rotation[a, b], rotation[b, a] = s, -s
        gate = rotation @ gate
        denominator *= d
    charge = upper_charge(np.arange(8))
    upper_require(np.array_equal(gate @ gate.T, identity * denominator**2))
    upper_require((gate[charge[:, None] != charge] == 0).all())

    # V[i,j,a,b] is the coefficient of input matrix unit (a,b) in
    # output unit (i,j) after conjugation and tracing the oldest bit.
    coefficients = sum(
        gate[o : o + 4, None, :, None] * gate[None, o : o + 4, None, :] for o in (0, 4)
    )
    difference = charge[:, None] - charge
    preserves = difference[:4, :4, None, None] == difference[None, None, :, :]
    upper_require((coefficients[~preserves] == 0).all())
    divisor = denominator**2
    return coefficients, divisor


def upper_mirror_check(w, h, charges, sgn, M_full, stages, margin):
    cat, zr, ar, ay, ix, em = np.concatenate, np.zeros, np.arange, np.array, np.ix_, np.empty
    af = lambda x: x.astype(float)
    d = len(charges)
    upper_require(w == 3 and 2 <= h <= 6 and d == 125 and max(map(abs, charges)) < 20)
    upper_require(0 < margin < 1)
    q, s = ay(charges, int), ay(sgn, int)
    pt = 1 << (w + 2)
    a = upper_bit_reflection(w)
    upper_require((a[a] == ar(pt)).all() and (upper_charge(a) == upper_charge(ar(pt))).all())
    upper_require(((s == 1) | (s == -1)).all())
    M = 0.5 * (M_full + M_full.transpose(0, 2, 1))
    Af, pv = upper_witness_proposal(0.5 * (M + upper_reflect_tensor(M, a, s)), q, s, w)
    rounded = np.rint(UPPER_UNIT * (1.0 - margin) * Af)
    upper_require((abs(rounded) <= 2 * UPPER_UNIT).all(), "tensor exceeds the signed limb range")
    A = rounded.astype(UPPER_INT64).astype(UPPER_OBJECT)
    upper_require(np.isfinite(pv).all())
    L = np.diag(ay([int(round(x * (1 - 1.0e-12) * UPPER_PREC)) for x in pv], UPPER_OBJECT))
    upper_require(min(L.diagonal()) > 0, "stationary weights must be strictly positive")
    upper_require(
        np.array_equal(A, A.transpose(0, 2, 1)), "strip must be symmetric along the chain"
    )
    ok = q[:, None] + q[None, :] == upper_charge(ar(pt))[:, None, None]
    upper_require((A[~ok] == 0).all(), "tensor violates virtual charge selection")
    upper_require((A == upper_reflect_tensor(A, a, s)).all(), "tensor violates reflection symmetry")
    col, P_sum, B = UPPER_UNIT**2, sum(x * x for x in L.diagonal()), upper_bond_table(w)
    upper_require(0 < P_sum <= UPPER_PREC**2)
    qv = sorted(set(int(x) for x in q))
    qs, qi = set(qv), {k: np.flatnonzero(q == k) for k in qv}
    qn, fc = {k: len(qi[k]) for k in qv}, [upper_charge(f) for f in range(pt)]
    blk = lambda Z, i, j: Z[ix(qi[i], qi[j])]
    A_ob = [{k: blk(A[f], k, fc[f] - k) for k in qv if (fc[f] - k) in qs} for f in range(pt)]
    L_bk = {k: L.diagonal()[qi[k]][:, None] for k in qv}

    def ends(O):
        # Sum O_fg W_f R W_g^t in integer units.
        G = zr((d, d), UPPER_OBJECT)
        for f, g in zip(*O.nonzero()):
            val, cf, cg = O[f, g], fc[f], fc[g]
            for k in qv:
                kc = cf - k
                if kc in qs and (cg - k) in qs:
                    G[ix(qi[kc], qi[cg - k])] += val * (A_ob[f][k].T @ (L_bk[k] * A_ob[g][k]))
        return G

    def overlap(G):
        return sum(a * b for a, b in zip(G.diagonal(), L.diagonal()))

    D = ends(B[0])
    upper_require(np.array_equal(D, D.T))
    upper_require(max(upper_row_bounds(D - L * col)) <= 0, "weighted transfer inequality failed")
    denominator = P_sum * col
    bad_weight = denominator - overlap(D)
    upper_require(0 <= bad_weight <= denominator)
    v = Fraction(overlap(ends(B[1])) + upper_bad_score() * bad_weight, denominator)
    u = Fraction(sum(int(np.sum(G * G)) for G in map(ends, B[2 : 2 + 3 * w])), P_sum * col**2)
    A_ob.clear()
    L_bk.clear()
    del B, D

    compressions = [upper_compression(stage) for stage in stages]
    # Frobenius errors in units of 1/M. Charge each local error once by
    # leaving the later orthogonal maps and traces in the observable.
    advance_error = ((1 << (w + 1)) + 2) * d
    end_error = (4 + 16) * advance_error + len(stages) * (64 * advance_error + 16 * d)
    right_error = end_error + (h - 2) * advance_error
    left_error = right_error + advance_error
    error = (
        left_error
        + right_error
        + (left_error * right_error + UPPER_PREC - 1) // UPPER_PREC
        + UPPER_TRUNCATION
    )
    upper_require(error <= UPPER_PREC)
    sig, r_kus = (-1) ** (w + 1), {}
    for ku in qv:
        for kv in qv:
            r_kus.setdefault(ku - kv, []).append(ku)
    A64 = A.astype(UPPER_INT64)
    Ab = [{} for _ in range(pt)]
    for f in range(pt):
        for ku in qv:
            kx = fc[f] - ku
            if kx in qs:
                Ab[f][ku] = upper_tensor_limbs(blk(A64[f], ku, kx))
    del A, A64
    nr_, tb, sb = 1 << w, 1 << (w + 1), 1 << w
    flat = lambda B_, s_, N_: [
        cat([B_[kx][l].reshape(N_, -1) for kx in r_kus[s_]], 1) for l in UPPER_FOUR
    ]

    # Multiply by the second matrix of each pair, within virtual charge blocks.
    def xag_pre(Xb, r, gl):
        N, c, As = next(iter(Xb.values()))[0].shape[0], {}, Ab
        for g in gl:
            cg = fc[g]
            for ku in r_kus[r]:
                kv, ky = ku - r, cg - (ku - r)
                if ky in qs:
                    nu, nv, ny = qn[ku], qn[kv], qn[ky]
                    Xu = [z.reshape(N * nu, nv).astype(float, copy=False) for z in Xb[ku]]
                    c[(g, ku)] = [
                        z.reshape(N, nu, ny).transpose(1, 0, 2).reshape(nu, N * ny)
                        for z in upper_limb_dot(
                            Xu, As[g][kv], UPPER_FOUR, UPPER_TWO, 2, float, 4096
                        )
                    ]
        return c

    # Complete each advance with one product after stacking compatible blocks.
    def stk_l(fg, r, s, N, xag, dt=float):
        out, As = {}, Ab
        for kx in r_kus[s]:
            nx, ny, Ap, Xp = qn[kx], qn[kx - s], [[], []], [[], [], [], []]
            for f, g in fg:
                ku = fc[f] - kx
                if (g, ku) in xag and kx in As[f]:
                    Af, Xg = As[f][kx], xag[(g, ku)]
                    for l in UPPER_TWO:
                        Ap[l].append(Af[l])
                    for l in UPPER_FOUR:
                        Xp[l].append(Xg[l])
            out[kx] = (
                [zr((N, nx, ny), dt) for _ in UPPER_FOUR]
                if not Ap[0]
                else [
                    z.reshape(nx, N, ny).transpose(1, 0, 2)
                    for z in upper_limb_dot(
                        [cat(p, 1) for p in Ap],
                        [cat(p, 0) for p in Xp],
                        UPPER_TWO,
                        UPPER_FOUR,
                        2,
                        dt,
                        4096,
                    )
                ]
            )
        return out

    def adv(H, od=float):
        V = {}
        for r, (ii, jj, Xb) in H.items():
            N = len(ii)
            for b_ in UPPER_TWO:
                bo = b_ * tb
                xag = xag_pre(Xb, r, [bo | lb for lb in range(2 * nr_)])
                for a in UPPER_TWO:
                    s = sig * (a - b_) - r
                    if s in r_kus:
                        V.setdefault(s, []).append(
                            (
                                ii * 2 + a,
                                jj * 2 + b_,
                                stk_l(
                                    [(a * tb | lb, bo | lb) for lb in range(2 * nr_)],
                                    r,
                                    s,
                                    N,
                                    xag,
                                    od,
                                ),
                            )
                        )
                del xag
        return {
            s: (
                cat([p[0] for p in ps]),
                cat([p[1] for p in ps]),
                {kx: [cat([p[2][kx][l] for p in ps], 0) for l in UPPER_FOUR] for kx in r_kus[s]},
            )
            for s, ps in V.items()
        }

    iz = zr(1, int)

    def end(xm):
        H = {0: (iz, iz, {k: [z[None] for z in upper_four_limbs(blk(xm, k, k))] for k in qv})}
        H = adv(adv(H))

        def check_pairs(blocks, bits):
            n = 1 << bits
            pairs = []
            for s, (rows, columns, _) in blocks.items():
                upper_require((sig * (upper_charge(rows) - upper_charge(columns)) == s).all())
                pairs.extend(int(i) * n + int(j) for i, j in zip(rows, columns))
            upper_require(
                sorted(pairs) == list(range(n * n)), "compression matrix units are incomplete"
            )

        check_pairs(H, 2)
        for coefficients, divisor in compressions:
            Y = adv(H)
            check_pairs(Y, 3)
            for s, (ii, jj, _) in H.items():
                aa, bb, Zb = Y[s]
                V = coefficients[ii[:, None], jj[:, None], aa[None, :], bb[None, :]]
                compressed = {}
                for kx in r_kus[s]:
                    source = upper_limbs_integer(Zb[kx]).reshape(len(aa), -1)
                    target = ((V @ source) // divisor).reshape(len(ii), *Zb[kx][0].shape[1:])
                    compressed[kx] = upper_four_limbs(target)
                H[s] = (ii, jj, compressed)
            del Y
        for st in range(h - 2):
            H = adv(H, UPPER_INT32 if st == h - 3 else float)
        return H

    # The symmetric strip has identical environments at its two ends.
    left = end(L)
    rf = {
        s: (uu, vv, [z.T.copy() for z in flat(Yb, s, len(uu))]) for s, (uu, vv, Yb) in left.items()
    }
    gc.collect()
    p = 1 << h
    lb_ = upper_charge(ar(p))
    cls = (lb_[:, None, None] - ar(2)[None, :, None] + lb_[None, None, :]).ravel()
    pos, cnt = em(len(cls), int), {}
    for c in np.unique(cls):
        cnt[int(c)] = int(np.sum(cls == c))
        pos[cls == c] = ar(cnt[c])
    flip = ar(len(cls)).reshape(p, 2, p).transpose(2, 1, 0).ravel()
    upper_require((cls[flip] == cls).all())
    swap = {c: pos[flip[cls == c]] for c in cnt}
    seen = {}
    mk = lambda sh: {
        c: [zr((cnt[c], cnt[c + sh]), UPPER_INT32) for _ in UPPER_FOUR]
        for c in cnt
        if c + sh in cnt
    }
    Ro, KZo, KCo = mk(0), mk(0), mk(1)
    for table in (Ro, KZo, KCo):
        seen[id(table)] = {c: zr(H[0].shape, bool) for c, H in table.items()}

    # Copy symmetry-equivalent entries. Check that no allowed entry is missing.
    def scat(od, Z, ii, jj, a, b_, uu, vv, sh, mir=False):
        ir, jr = (2 * ii[:, None] + a) * p + uu, (2 * jj[:, None] + b_) * p + vv
        C = cls[ir]
        upper_require((C + sh == cls[jr]).all())
        for c in np.unique(C):
            Hm = C == c
            pi, pj = pos[ir[Hm]], pos[jr[Hm]]

            def put(x, y):
                seen[id(od)][c][x, y] = True
                for l in UPPER_FOUR:
                    od[c][l][x, y] = Z[l][Hm]

            put(pi, pj)
            qi_, qj_ = swap[c][pi], swap[c + sh][pj]
            put(qi_, qj_)
            if mir:
                put(pj, pi)
                put(qj_, qi_)

    for r in list(left):
        ia, ja, Xa = left.pop(r)
        if r < -1:
            continue
        for st in range(0, len(ia), 128):
            ed = min(st + 128, len(ia))
            ii, jj, Nr = ia[st:ed], ja[st:ed], ed - st
            Xb = {ku: [z[st:ed] for z in Xa[ku]] for ku in r_kus[r]}
            for b_ in (1,) if r == -1 else UPPER_TWO:
                bo = b_ * tb
                xag = xag_pre(Xb, r, [bo | lb for lb in range(nr_ if r == -1 else 2 * nr_)])
                for a in UPPER_TWO:
                    ao, s0 = a * tb, sig * (a - b_) - r
                    if (s0 in rf) and not (a == 1 and b_ == 0) and r >= s0:
                        mir = (a == 0 and b_ == 1) or (a == b_ and r > 0)
                        a0 = stk_l(
                            [(ao | t, bo | t) for t in range(nr_)], r, s0, Nr, xag, UPPER_INT64
                        )
                        a1 = stk_l(
                            [(ao | sb | t, bo | sb | t) for t in range(nr_)],
                            r,
                            s0,
                            Nr,
                            xag,
                            UPPER_INT64,
                        )
                        TR = {
                            kx: upper_normalize_limbs([a0[kx][l] + a1[kx][l] for l in UPPER_FOUR])
                            for kx in r_kus[s0]
                        }
                        TZ = {
                            kx: upper_normalize_limbs([a0[kx][l] - a1[kx][l] for l in UPPER_FOUR])
                            for kx in r_kus[s0]
                        }
                        del a0, a1
                        uu, vv, Yi = rf[s0]
                        Yf = [af(z) for z in Yi]
                        scat(
                            Ro,
                            upper_limb_dot(
                                flat(TR, s0, Nr), Yf, UPPER_FOUR, UPPER_FOUR, 4, UPPER_INT32
                            ),
                            ii,
                            jj,
                            a,
                            b_,
                            uu,
                            vv,
                            0,
                            mir,
                        )
                        scat(
                            KZo,
                            upper_limb_dot(
                                flat(TZ, s0, Nr), Yf, UPPER_FOUR, UPPER_FOUR, 4, UPPER_INT32
                            ),
                            ii,
                            jj,
                            a,
                            b_,
                            uu,
                            vv,
                            0,
                            mir,
                        )
                        del TR, TZ, Yf
                    s2 = sig * (a - b_ - 1) - r
                    if s2 in rf and r >= s2:
                        TC = stk_l([(ao | sb | t, bo | t) for t in range(nr_)], r, s2, Nr, xag)
                        uu, vv, Yi = rf[s2]
                        Yf = [af(z) for z in Yi]
                        scat(
                            KCo,
                            upper_limb_dot(
                                flat(TC, s2, Nr), Yf, UPPER_FOUR, UPPER_FOUR, 4, UPPER_INT32
                            ),
                            ii,
                            jj,
                            a,
                            b_,
                            uu,
                            vv,
                            1,
                        )
                        del TC, Yf
                del xag
        del ia, ja, Xa
    upper_require(all(a.all() for t in seen.values() for a in t.values()), "missing sector entry")
    Ab.clear()
    seen.clear()
    del left, rf
    gc.collect()

    # On each reflection orbit change to even/odd vectors. A pair of
    # reflected states contributes (e_i +/- e_flip(i))/sqrt(2).
    def split(table, shift):
        ans = {}
        for c in list(table):
            H = table.pop(c)
            u, w0 = swap[c], swap[c + shift]
            x, y = ar(len(u)), ar(len(w0))
            for odd in (0, 1):
                i = x[(x < u) if odd else (x <= u)]
                j = y[(y < w0) if odd else (y <= w0)]
                if not len(i) or not len(j):
                    continue
                a, b = u[i], w0[j]
                pairs = (i != a)[:, None] & (j != b)[None, :]
                single = (i == a)[:, None] ^ (j == b)[None, :]
                fold = []
                for t_ in H:
                    mat = t_[ix(i, j)].astype(UPPER_INT64)
                    mat += (-1 if odd else 1) * pairs * t_[ix(a, j)]
                    fold.append(mat)
                if not odd and single.any():
                    raw = upper_limbs_integer([v_[single] for v_ in fold])
                    val = ay(
                        [isqrt(2 * x_ * x_) * (1 if x_ >= 0 else -1) for x_ in raw], UPPER_OBJECT
                    )
                    for Z_, v_ in zip(fold, upper_four_limbs(val, UPPER_INT64)):
                        Z_[single] = v_
                ans[2 * c + odd] = [v_.astype(UPPER_INT32) for v_ in upper_normalize_limbs(fold)]
        return ans

    Ro, KZo, KCo = split(Ro, 0), split(KZo, 0), split(KCo, 1)
    error = 2 * error + 1
    B1, B2, B3 = float(1 << UPPER_BITS), float(1 << (2 * UPPER_BITS)), float(1 << (3 * UPPER_BITS))
    to_f = lambda H: af(H[3]) * B3 + af(H[2]) * B2 + af(H[1]) * B1 + af(H[0])
    vp = lambda c, tr=False: [
        None,
        None,
        af(VC[c][0].T if tr else VC[c][0]),
        af(VC[c][1].T if tr else VC[c][1]),
    ]

    def rproj(H, f):
        nr, nc = H[0].shape
        Wk, Vk, M = [af(x) for x in H], vp(f), [em((nr, nc), UPPER_INT32) for _ in UPPER_FOUR]
        for s in range(0, nr, 256):
            sub = upper_limb_dot(
                [x[s : min(s + 256, nr)] for x in Wk], Vk, UPPER_FOUR, (2, 3), 4, UPPER_INT32
            )
            for l in UPPER_FOUR:
                M[l][s : min(s + 256, nr)] = sub[l]
        del Wk, Vk
        Mf = [af(x) for x in M]
        del M
        return Mf

    # Upper diagonal envelope for the projected face density.
    def p_bnd(H, c):
        nr, Mf, Vct = H[0].shape[0], rproj(H, c), vp(c, True)
        Z = cat(
            [
                upper_limb_dot(
                    [None if x is None else x[s : min(s + 256, nr)] for x in Vct],
                    Mf,
                    (2, 3),
                    UPPER_FOUR,
                    4,
                )
                for s in range(0, nr, 256)
            ],
            0,
        )
        del Mf, Vct
        res = [x + slack for x in upper_row_bounds((Z + Z.T) // 2)]
        del Z
        return res

    # Screen with floats, then sum only the exact, nonnegative lower terms.
    def p_sum(H, c, f, uc, uf):
        nr, Mf, Vct = H[0].shape[0], rproj(H, f), vp(c, True)
        uf_f, thr, sm = (
            ay([float(y) for y in uf]),
            1e-15 * (float(UPPER_PREC) / float(1 << 52)) ** 2,
            0,
        )
        for s in range(0, nr, 256):
            e = min(s + 256, nr)
            K4 = upper_limb_dot(
                [None if x is None else x[s:e] for x in Vct], Mf, (2, 3), UPPER_FOUR, 4, UPPER_INT32
            )
            Kf = to_f(K4)
            ii, jj = np.nonzero((Kf * Kf) > (thr * np.outer(ay([float(x) for x in uc[s:e]]), uf_f)))
            if len(ii):
                l0, l1, l2, l3 = (K4[l][ii, jj].astype(UPPER_INT64) for l in UPPER_FOUR)
                for idx in range(len(ii)):
                    az = (
                        abs(
                            (int(l3[idx]) << (3 * UPPER_BITS))
                            + (int(l2[idx]) << (2 * UPPER_BITS))
                            + ((int(l1[idx]) << UPPER_BITS) | int(l0[idx]))
                        )
                        - slack
                    )
                    if az > 0:
                        sm += (az * az) // (uc[s + int(ii[idx])] * uf[int(jj[idx])])
        del Mf, Vct
        return sm

    J, VC, P, slack = (
        0,
        {},
        {},
        8 * max(len(t_[0]) for t_ in Ro.values()) * (error + UPPER_TRUNCATION),
    )
    for c in list(Ro):
        H = Ro.pop(c)
        _, U = np.linalg.eigh(to_f(H) / float(UPPER_PREC))
        rounded = np.rint(U[:, ::-1] * UPPER_UNIT)
        limit = UPPER_TOP << UPPER_BITS
        upper_require(
            ((rounded > -limit) & (rounded < limit)).all(), "basis exceeds the signed limb range"
        )
        tV = rounded.astype(UPPER_INT64)
        del U
        high = tV >> UPPER_BITS
        upper_require(np.max(abs(high)) < UPPER_TOP, "basis exceeds the signed limb range")
        t2_, t3_ = (tV & UPPER_MASK).astype(UPPER_INT32), high.astype(UPPER_INT32)
        del tV, high
        VC[c] = (t2_, t3_)
        nr, Vt, Vc = t2_.shape[0], vp(c, True), vp(c)
        for s in range(0, nr, 256):
            for idx, row in enumerate(
                upper_limb_dot(
                    [None if x is None else x[s : min(s + 256, nr)] for x in Vt],
                    Vc,
                    (2, 3),
                    (2, 3),
                    4,
                )
            ):
                a_ = int(row[s + idx])
                J = max(J, a_ + sum(abs(int(z)) for z in row) - abs(a_))
        del Vt, Vc
        P[c] = p_bnd(H, c)
        upper_require(min(P[c]) > 0)
        del H
    del Ro
    gc.collect()
    upper_require(0 < J <= 4 * UPPER_PREC)
    scale = 1 << 52
    uv = {c: [1 + isqrt(scale**2 * x // J) for x in row] for c, row in P.items()}
    tot = sum(p_sum(KZo.pop(c), c, c, uv[c], uv[c]) for c in list(KZo)) + 4 * sum(
        p_sum(KCo.pop(c), c, c + 2, uv[c], uv[c + 2]) for c in list(KCo)
    )
    VC.clear()
    del P, uv, KZo, KCo
    gc.collect()
    return (v + u + Fraction(tot * scale**2 * UPPER_PREC**2, J**2 * P_sum)) / (4 * w)


def upper_unpack_trial(raw, w=3):
    d, n_orb, np_ = struct.unpack_from("<HIB", raw, 0)
    off = 7
    charges = [b - 20 for b in raw[off : off + d]]
    sgn = [1 if b else -1 for b in raw[off + d : off + 2 * d]]
    exps = list(raw[off + 2 * d : off + 3 * d])
    off += 3 * d
    bm = (n_orb + 7) // 8
    mask = np.unpackbits(np.frombuffer(raw, np.uint8, bm, off), bitorder="little")[:n_orb].astype(
        bool
    )
    off += bm
    nnz = int(mask.sum())
    sb = (nnz + 7) // 8
    neg = np.unpackbits(np.frombuffer(raw, np.uint8, sb, off), bitorder="little")[:nnz].astype(bool)
    off += sb
    mag = (
        sum(
            np.frombuffer(raw, np.uint8, nnz, off + p * nnz).astype(UPPER_INT64) << (8 * p)
            for p in range(np_)
        )
        + 1
    )
    yp = np.zeros(n_orb, UPPER_INT64)
    yp[mask] = np.where(neg, -mag, mag)
    q, s = np.array(charges, int), np.array(sgn, int)
    fr = upper_bit_reflection(w)
    pt = 1 << (w + 2)
    fc = [upper_charge(f) for f in range(pt)]
    oid, orbs, esum = {}, [], []
    for f in range(pt):
        cf = fc[f]
        for i in range(d):
            for j in range(d):
                if q[i] + q[j] != cf or (f, i, j) in oid:
                    continue
                mem, chg, z0 = {(f, i, j): 1}, True, False
                while chg:
                    chg = False
                    for (cf_, ci, cj), cs in list(mem.items()):
                        for nf, ni, nj, ns in (
                            (cf_, cj, ci, cs),
                            (int(fr[cf_]), ci, cj, cs * int(s[ci] * s[cj])),
                        ):
                            if (nf, ni, nj) in mem:
                                z0 |= mem[(nf, ni, nj)] != ns
                            else:
                                mem[(nf, ni, nj)], chg = ns, True
                for k in mem:
                    oid[k] = -1 if z0 else len(orbs)
                if not z0:
                    orbs.append(list(mem.items()))
                    esum.append(exps[i] + exps[j])
    upper_require(len(orbs) == n_orb)
    perm = np.argsort(esum, kind="stable")
    yi = np.empty(n_orb, UPPER_INT64)
    yi[perm] = yp
    M = np.zeros((pt, d, d))
    for pid, mem in enumerate(orbs):
        val = float(yi[pid])
        if val:
            for (mf, mi, mj), ms in mem:
                M[mf, mi, mj] = val * ms
    sc = np.power(2.0, 0.5 * np.asarray(exps, float))
    return charges, sgn, M * sc[None, :, None] * sc[None, None, :]


def certified_upper(*, stages=UPPER_STAGES, margin=2e-09, h=6):
    """Return a rational thermodynamic-limit upper bound on the energy per site."""
    raw = lzma.decompress(upper_decode92(b"".join(UPPER_TRIAL.split())))
    charges, signs, tensor = upper_unpack_trial(raw)
    return -upper_mirror_check(3, h, charges, signs, tensor, stages, margin)


def enclosure():
    """Round outwards, explicitly absorbing the finite-block boundary cost."""
    started = time.monotonic()
    lower = certified_lower()
    product_table.cache_clear()
    gc.collect()
    w, h = 3, 6
    t = h + len(UPPER_STAGES)
    bulk = certified_upper(h=h)
    scale = 10**9
    lo = Fraction((lower * scale) // 1, scale)
    hi = Fraction((bulk * scale) // 1 + 1, scale)
    edge = 2 + Fraction(2 * t, w)
    side = 2 * w * (1 + edge // (2 * w * (hi - bulk)))
    upper_require(side % (2 * w) == 0 and side > 2 * t)
    upper_require(lo <= lower <= bulk and bulk + edge / side < hi)
    upper_require(Fraction(-3, 4) <= lo <= hi <= Fraction(-1, 2))
    print(
        f"Bulk upper bound {float(bulk):.12f}, block side {side}, elapsed {time.monotonic() - started:.2f} s",
        file=sys.stderr,
        flush=True,
    )
    return {"interval": [str(lo), str(hi)]}


# Self-contained numerical proposals. No executable code is decoded.


UPPER_TRIAL = b"""
E!!!!!$KpArHT8oaR[g'W2aBrm2uq/c%U}FXe>yYD!'M|J0&lz1vF*!l6GRH}4AJ#*:[^6d,,rwJ-w}c*5ye;Yd|@Mud!V!'BSJ5LK=F6Vg(.9#XWwI;7U:4blm?%}S2qEizJE|rB?fybj+nsy4Z!p=]c^lB7MSB=Obq5DSrUyYKS{r[~r4xW@2IOO$U444)eTq:UOg1iK/7*]xW{=nk@=A'gvuFR<?puleW6G4krE%l[5UM=3E;kc[d3KJ!ob`xK/tv&J-m4OWd4ok63?A+xN{D,`H./|,`8)P#<gkj.qu(ijl+(Cr7TGky*[DE%eO1<DWi@X^DY`-##K3XH3zjKsbM(YvN#$W1:]vsa==$;-=AIZ?Bg3k,#3v!7D(}(+@g3HHu0/`n6_H|>ZJwnOZRj{~~AM*>&HVYGhC/4r.1'u!LL,zuTksq:W?FTmMgMk<AdaRaO}._8LH0bdOm[i@4y1)MRm9SI}zLCyjZie-QYt,m:':wI+heru9*izg8JuKd-~eW}I,D7g]C_Z#Lu~-&I=X^HLcbJ;WYdP=ochEdar90cpLJj00~9$|dus2K>bY{{jZ.n|9l2ArwG'P^ZOc(gmhLq<wi=i},%sO2O}^?6k_J]xFX|u&UB444~MA:kmiVq1:(vO4uI^78fh'uKdB@P'^~=<P;?,*PwmcgvOqw]YQW)w%<'0j'`8)LZsUa>=B41J6^'/T8H>J}XKlgI#?oZ1C|KPnc::%RM7*}]?`pl5juVGc$M~=f)bflE[NUWI%p:nRw,V1k7;%cd`7N$UA:%ti=?A6*GfGA}*?anR#.'g[BwRzxz[8:UN%Yp~1G<IZ+Cz<o^vj1=mQ.m$X;AL8<#XD?`f$Cf1wBGB0c2A)xxPR=vpoH#v:|_51*I^jJ,_Ei>*oHRQx3=d:0h]P5'[>&u%OiTV}IX(`yQYaNHf=^nGwN@hN}3nM>m'?3CjN(wjy?-u@xs!/z_Cs)0'|l:=k{1`a=Qc(f1z7XGE8L;'R_
7t<-ASipxz5E.+FS=HP'u8v)l1BaqqGjk.VPeEm~JIuy$l#SR][on@`#!H<})]OaV)7y,By8J6']t;]HQM=N[u@FC01yyx'L}_/)Vz|q+#r3Lr|`%2!K#w#>~+TVb%}9wfh53bky!L?ZO2~IW:si50,R.|[[,*GcVnC=wD:as>LE|c.GYo*{fR3&2hvew1;st.hK2=.>KsiF!}240)]Xv>c{r3n08o]7q<a]P<=KTTv;_?Np2Xm@._i~g{}wSI%<ZY1Su;MAGFRFN~#Y;(/eAl%;eu/J7Y:Q!g9)16k|G?5!@9W@'a~w#+S.r5X_kQmuZPJM>/G'*5f3F#>X4205!yFm<FjT*f^c+lBm,zLBG~NyAQwMc8EGVH`&7)z%WO{hYo,?0~zP(G~9Y50)=hLCZ~0_i^hC32dNs|J'|0.Y?.2Ci8!q({$h:|M#%*TCOAK^uMHt$=e6nq!p69-xt2|S%,h<4?vTm(tBRIu>z2u?YGrxG{i=mlB$y3.1anJh/~7$R`c|pa%EWUz=+)y.Q^mh!]nfs=`r`j'3x'pC+Bun.QCE>&L)s$hr}nu)!$^g$Z^:ojKk'H8@4*IX9w1RI)j~dNvDhU%DQn%t,BPC?2|Oi;F`k,nJpkSyI:glu@C:8)R%{eruv}Q^$`{.@1?z`3V'j_T%x|`fxwp@@GM?qaYi7]Z5icS_^#L+(O;e=dTJ1Qmb$L|(|3TCs-=v1%b`?[tYJH(9`~7fMeiTMHBwRCCRp4g~n6kETP~5al(@6kd754xr80{i_6-VensM(6,x=!Gjfs=z39=rLY}g6}_g?(Jb(UiI#^;-TdX$_ymQ<~Qm#2]5=Uc=kEQCG6rb35zCH'43[^O2S=%gKuO+}z7}&{MD9oAr[|V+?hs|O1`A)q-d2}pNtt(#vPfFVmVumiO(7QqbUnZ^8]]{~nzHYCiytFeJm,e{_.QahhvpDDpf@OKT,b[QK<l,Fl2DO/mUA]&^y]ZNzFr]`C-`?(XbB8r,A2M]
FwO67RUN&@1N-~k6FZj&a7Jy0OR$|~m}R-'BB(84gq3oD#GIY#@/52e02MzS>pH,3|(32d8b;#e;~r'e{*:nJYG3w#e';L0EBZ726a/.0XewR]EyUy5+`tEo~^WWA8R-AcnY.xrFWrOJI52'R:HAe303T5_F[dyWO^qd)d<M~-0'obbQm+9`GQ;|(e2?:.YQZSXIDX#xy1<rA,=Uu+@gz@E5Be@V1SC7bh{eFG<-CvX:6BK&-%J!#{:CQc<f}hs#8|}JHeU+JCOHgF<S~Q`|a]/omf.X{$&/@6!2MD@tB]]ZVQHp[,[>h-L:*~(XTfUY+&$CgSE^.|Ko&+0c*BC>aVdaofN1zd+vPuv8kA.v55{(5]kaipH+bAGmB*K!iPqw?6Ek5.!Jnt[.aBBmj$iFfT#88PcfE`x%p$zZ6`C7W^o(O~X7q9{;=:-Kaj{_z:qij:~jsu7%!pJ]F$q2;xGQ}sH[Tj*aEOkkB/+,kPkndD&9u+e^fsqtKa)>=~*BlPpY0PX2|B)ijcG:%6vwa.nq|d7R]bp3|(w:'/oK68OLCoQwKnOylJoHDUPo!5#gEm*s$YaE(49yhSb)U;T$^IYiS+xBp{S>4QXv<ww}4LBokk}4k|733`!@TRd]PB&-}E<rqemZ>k]qosccW=`J.q1@Zq]jy]0*q/MwB;K|;#xD8z'`Dzh@Wk8lMjo.m]R<hd&0PbvxN/~>yoJ<YpI!D/%;*N)}_;~s.cv8GqC6L9kI;dyez/edE(@p'WA5M`a]'qqM1m,ZlrF3y)?*,8[zj0n)?yj~.syo@A5&CW+[McTUcuFDV#H,*D}GjaLg^GN@9E[.f+mb`nF%Q`2exzd#rg*|u>?exr0=#e~_C&Hb$]Berh~ml+fN8:D/5NZ'CdUlFE:t,Bb;&;QS~4k87jHQH3^NL+jO+gk-(ub~wVss?lSxS=ssjd_-'s+V/@`XB3y`j@KZV,9*?z<FyflCIWU?)vc:5JkP,f7G/*7U-sdW~T(S
WL8?x{hJ5q,q3i^xl_$N30roDs2hNOvD#Z]^SMj9l.PgR>{SXKHqEl1e+<7M+P]Sq<OxPz&dvQi@rm/|}Rb-&t<q)f=5wDXI/Z4#kk*}%'Fk-fqW*;TW^R~o'/nkP9Ck6#YL.{)|Y).k:){73T)=>x~N>*_-}r<2bg,<AwdQHU29;?lCZ2<xyWmY.`sD=(e2WPb#t].d=4aQRKfBN=B^)<HI.)eE{T'`G<P|a3QZVvwNl$a_#[|aGEz3^7K#=]z7i5;kU@zfT{yA+VYr!+b*5qo3vMn.vfH^TVK!w{hcah<KlXV.F<[N+<{6ihizB0cQL]7IEZ-yG'@,>(VUCP(h~=e24&:m*(P]ohx.^9O__1LnGhq&=73hRFA$jvU&a$C|!hr92V$Cr0MgfjcYEGRvzoxSQUC}W;~U>Ppn1|#n]6qH[ZS{UJLF^hgvxCjl6J=B>hgQYY>NM,!qonCr`C-%(kH2%cwm{]S$p<R2Q&]!PDc&:`3UKEzE#S^x=wB{I;[9y.a.(<3%HKev0%?)izGfgIJ26+.JGO^V3|bV3u8CiGBx[UE'iZYkJ#t[3tooJ>yXn>Q<eR+]X(#AV^)f|@[}09p9D@Nc*86WvJq0l,*d<}>W-K|J8zB:i$Q!UJ4SxJ`8-1.|WU,@iAu[#S7yX!,4UT!|Y[h'4;<|ryB],]8(Qgh:-nv<_R^JnBM?6$&,W`S--qL}48SOAGFxS]Ge`>kx3BvHyVxpIWJXW<VzDD^3.Ae6QMdE(=?wI}M_8!M0.G$vpkn19W9yq!ZrI5&:*xSn$`a+_!rnTcdc<]f(Qod]ZQ:Uyvy^5{l_+-`5G@*OAp?YH7>+wZB1-8(0~b[*;a,+Wl@qF*9cZq;,1,>5]y>^RQza[e$7>5}7V&0m;IETd5v0NUG#b0q{)#O+]LYnh0DV/2rlw@%X%ekbKR0c']-v45wM5|d9Y!b*>b7<o+A6LV+>r'i]~>Y-[[iuL>|b[VcfJbQn1BI%X#];9S^M)MmT
0m}Eys^f-69e!K>=|sMuJ^|?ED,X!7h#fCf2-#35MC:m#96pCf[Unw#ME?GN'{caQB4uS`:87SCcm?vA7C483PlfUjFL^Hr..0@mZfTNq`@$,*|C>%k@I$<~;A[Qs'*]4JEexIa9hN*AnC|NHFdakQQl&JVqVxg|.8;kR*kG+t)9TDF?%;XP0(<f%xBYQB0m])/G6*W&Fn$<D|}V&T#0>-?A:0WV{/KCJMf<+{Jnagh65yzVX|ugcJ>6<R}!<|et*?,$HQ$|rdrI)uYw<E;6HTgJ]j~Wxm6ne,@.;q+1$~-F!@7qDh%`L+WhUo&+a!%a?;$RzqM7Wc(tMZ=*w)6M[zmak`Lf7Sidb&+<_euMgjbzep)vAOl]*MQ-^o24lapNxGKo>;;B?edT.F,=1'nzG$U~7@uAe19!6.t!R5P`0RFPIpx-RZCW-O2x.;QWnVi_uv;K}mV#:%hn5CU=I*ENGM~S~&q(7c_k`Fc}-,Pd3EBMU'Ti:5>u@oh7bc*byOtAXrg]N-uoM+hdnistMcRQ7#Y<:BW8zoZZcB{S8]_=>DW03D1INm>Qp$-n}q5qUKJb7mXgJ7pl6k-|V]yvI*29u,`6Pls8!8k|B!_=Z717{<n0r=fnkDV[1>&o8GH`We0r&4%+UD/0{r,Be[]qh=}D[51;{9R9?3B0O%'mo;]!*])OO|X&QXLlkgu>7~:[{AXOKiRY@pctI&$]c&`1P+(E+trc&qZfIQt+u>?*qa`8A|=f'w'3m+mZ]1*z{oxz$nsSp|]S{T;+58myb@R=,eX$L9$Y(xj5qfW)=az/G7)-.Xc3r1:+JoZ[3IB1|tB/c_G%|}6sy[t[K%a#I8`}(s$V2<_?eF9u1l#vNd':kZhh/[xjw24-9Nou6t1Scwq5$P<#?|k{2E8|>XvU7g]&F*mXr>^N%6,HurR5n9ik+8%*8T(AmeeEUb4Uf/G,IB'BVfE?L3(PMa%7DP/MJfCA=?dL.&Ym74Kfi)?B:({{)_G-
8;,IMSncnKfM(k]hIgV:x-jlgB%_!nv#q>*/2sn]v!Ln6=G7X9^b#<!I(0vpBMJT[8pI*rzWB4oFi>35O'Qxy1jg}.%;yMRD^HB&S-^J~B1V=e,(B2s}x,X~mRMr+6<4u(W3e-n?7uU0aSf:dC<DLN:oSURZHq%tiMS&!H<zH3ZN|z%]`f*;_d=#dgTlFIlTi_$b33Xt-1Qv[*m%UWvwB2A9MUq!@r~:[r1!Z$wFDIz:pV&4sA6E*`9mLS_,s,%.'Ro6kfJt(c/QS@&|%^NQvxN*]KcHhMStV5D4jLHNcDLC$Ef!{^2E)'UU%zR3dR<*Fx))[S)W)ptsyFlG~8I|_`bjpSb^Cs5S|!Y~4;p_#_NU.N|R~XL@4MkJt6Q,8($'!c+dCC=h/D&U?JmfPro359^C06xi_kR&/Eq^.?Uy#W`J[^{E]xGB@`a~<Fl;qij}YzC,XUw[2FV^SN2q$C}Q?krG.LU|[yVM~G.VFe]cT<6|?@a,s%L}(NK#Rs+c0tzh?in'Fl~VC]as.negC6pq)10d:$f&1&A0R(Fb?m,KVw{c<v]UTjZo=Y*'O7cXWwt@hadc|eF[#5B6?h4YU'ZKjBi|~?t-AcO)ZcKyoOVB3QDB<=AZt>5i<[>83B>lOxZB9pBfi_q4Dsq:wjQ$;~i~DmXYqi71S4=cDnX&d%G+w#4~8cX:K`v`FYi``lC4`LBb<py9Oh[1&m.5K5][i$PrNa;apA0bl7!'$F$FwUeTGc&{JaS}o4w_e34WL`Xh6{W685LP^-}]JMS}GC>wEw}qd6/FaKC,1LVcGA+.AA^95vBW=mAo:3*KW!7b~MtOjKYZrdU!cj|Z{<<kNS4QSzyd#bylj2BfvaUC>8k&.w:!VCBZnZkxb!<1AQPo-O[5pQr2i9#$YVNQ:v==S|*^??7Kg0=u&4t_EXun01p1ZDo'EJl1,)t845=GS~]~9p@|OnHjs?OzwLH|}luXI^sA$1fes-euf&eH175XmYRl}_=`
uOU#6Kytd^c~+0|j/@b!Xs3],9/Zn>eWPvy+{x_?oP(8zA<+(`eH*y6/dE#7NZ?uBI%nfbt}:Ju:4jCJZ#~UQ~{nfZhxKO;Q?=eK2PXPN/M<XZ8X`RMP)OZg}do4ThcpZ]F&[4|]PcB>ah4rSn%_tS|2aeWy;(9LobuX6h014!#UQIZ|k1^_5{]^u<`frNUMn]=u'%`p|x$a&?ZEwu0q;^O,$fPhEm_R:csJczcL=~ld#3JX6d45gQm@l&%tWtf[,YF%CYQ`]J3C=FE)LP;4|wtw9&UEThMW3C36DC8n}UsCQawm_7(Jh@n@twrIQ|P/?=7%Gyg]~:D-7g^A+{gcSjC/gZ<(6^L3o;04^EVx4'$4%{rk*2'M0D7kN%;y;}(lti5LjQr)cl'2-j^k|&'8{~q_tnw{(LMAS3o6(Y>BG[S/3).4;?caQ=Efa4TM3'>+7L>xDf|0$YzBSwIA*5t6SUQ?RydkJoZ.]1Nc,/4a0?1FY{x73gS}={e.fO[b!MKU13_:eo){mDLo6YB?]wbk!3g!>i.o#c^d!x3vV])7,dRs6a,{xPQNXMA,L'i2_]:=pL47b<(00Q9fa$d&+VI|1.}Qa9em&0sES#S{7:zYQ^-xBNH58:D[{@83TF&lR;1R:_MLC%`o,$XsYW'N4R.8w[1,SRz5q![U(OGOOk'?(`AlJ>iC>7~tld(#?@kP+>cnHd7wBKG*sfAW(+|+8[LsG&A!6d]HTuUSXhz5QJW/e>kU6hYt<%U[F&KG((-t,IEK=?~Ol=e$}`:gb7@J9ubhoD9EZ+X[j9gJGd+5kWz>NPY=KIn,=&HMS/.]q*8ZQw(1E;_@P)!DcL!}b~t0KFYW5YEN?&1&Cs}R=*?/_!7{=]F@O;Z-uz1{F)?6`._=lZuoRh?%I$tA)MI>Hi.)`N<G]?.HI7*LiV-o'BK2rZ5KhxsBH~Q<YRsL9:T`9<o&a%%Vq7XOc)(=!mgA3Z@VJVdHp}X?<m9z:S}2>>0Db'$M
DS:&wwgX^.g*=::O{pc[NNKcq7dE#fN}petAW){_RA[tQZ0}TjArWT)Wk:{wHDNJwJ0e7BE,(ly;.NQT<eii4E9.3x,fIIOF3K7;qjq6iq^52yBkpR;Ys6`7+A-??+uUEI!rv]x}O^>aI,+?B>|.|8F;Ys{[:vVjh1lg!cV,*Av,7]}d2qCZF`3&Z?c0G)@{s4gYjY$j*e'0w.8IDoP<f5<3k7]FL;3JMZF;X^VSDa$EC0R=4I*cz)seI`er@ZEl$Uv0udSSz5XO4gQzmloaVDU!{q3k]gGTg`;aX;>&ba!l74P2c9z#B0ITxV{[DBatBJ'jS1ZudDb^&jK=NlzR9j'FWpwT0$wGSJ*a#usmQ_JdF&SlJVnNv=?~{Z@7`3)r!i;aV*C_5l}2b`iL*!{s$V~1.}H.zX3E_'=k|`:aEo3LI7kv{k6P1t~Ix+I<y{sFBX71`X''e;M@VWKPNQC8+'a>r%iAb=KcLduXHJt9lIV#(r:U7}7cqebij-j=bj'?mE%9;)IjP%/3cG5!#`XTTF'uOSDQjIv<~Z,a?o]4O!Lz=;*8=Fb?zoiqb=L-5nA{MB@Xl[53Jwk]7*2e!|oAO9PsYo=sX/A.kE3.gvHr3!gRY}iV<hw]UsumGAAk)*^kU*P-E2>r@1JkYG5w%#=hlv/v(I7-Orx>>Q=D01^U07+8D')8[]vS~JN[DP7`]e>W3)V0vg7PEUA5W.gwVGivwVVO/W.CtvPPaQCfrsLC<c)V_g1ByU|8NtXfd/E8r!Z_U>zl@-E|N!xeE#{SU/%Ac(#FUI>q[.,nC|lq,nV6FpDexa&z!G^ut2iMFbVciK#&m#$Y5YTuH&LN.25!;&hXK7,4Ef7@`4*N|<%Z]nZjzyW;~0@w1g$Sq(h~#q<fSG!:UH7UV;K)'R._e`,y9%M~,n7%.WQ:Y>mlCA,+GIoi{gi?;q$',8j5*89t!a9>/27/O?',Os]DmRy+9HsSX+|fW/e4^sQ7_'sKgqs3t;$G
DN~@F6]naz:slJ%Cbb~K{.HWq[;p8.ho}iX0S5^T0L*N{z6(*-|+VKw/Ah[((cE9'Y823ZEH[<8i2(dmQgB,Y_{niWYqOAzHkNM?+]7-].O%h9gqzV9x@k0_0?6YKy']?hj2H{7D'&@R<PtDREL%FEN&Qv8lEQESBr^3Rtan>E<J/H-Cu7EPSW0A-oXTaJ=e/^[~,'RL*to>6QO.P4YzEvp.'U|{52Uo0YPLVDKL-t$[b1gFgC=P4awd?4PB+owI4#$~MW9G~-L]AQ(MCGj0Z[;R<!V'=!WB:<Z4p3(:^iBsZ74Mt'%qtkeU>@BkDjB_9u5Ye,@)Nq.h^EvRm/4cZ):DERHBAtJ0c|gsDX/XZ`9$WkHP^])YX'nZOylbs7:=}fi4Qua4%mxrwnnD=7`G!A}Wt~9_;Y*FetD8Jhfo{/`c{'f[tN0t4l]qiFJ?LwE{.%Pl6iwrFc~Wc;2.-oNa]/lsuPp?p,@R}GakkB-@Y_aV:)gbOWZhTVgOCMgxp`|{z!%U.<Y-Re:.cygj-<_pIL3AB8G]FMoJ~f6IN(POZen8b8GrW38zeH4xqaUwOhROgU>HJ^]f`#^a*ISO-0J!'Amu5eC7sAf6un`=1g~>>^2s/IM^qU*d/07:(tI/`OQSA.T#_iUMCH9{p*utJ`t}`Wb7,yR[Zq!2d[CwNt#swh??1<gD-x?,Rg0f58p>_Ut+>#sf?4lNcVk^0Xj7>.sIH]'~?WZyk[Q7*Cv51;NWR_50A,:X.=v^c!K0Mb{^()Rgz?]UTNa]@.I8Yv'&DNeM=M!Jc/aJ0=*LbcB)lUp,H3-GXb.,1u?>^<7`&7}xCar-s*b=DigY,nYvnjEk?G~-)o'k!yrtpWG'L7sps6SwXuJh41F&.m.k$,ul.Pc<)hleou`oo&VUw[]]]wGjJ}XhnF`J{$n/F
"""


SEED = b"""
Tt#8JW?!I8IO)_k_wmE5.4'WP#<#;5ux;M:ttL)xnG9+U^7#<?f9Ooqp/oOoMK}WaP9@c^P.w4-O;_(se<}W!GJiGpU1T4kD;dOlbpYT+rgVSy!Wr%#lo|XWaty[6=_*$*U]%^>|tUXAoH&^eX/dH_[p5|2N>w,vEY[YwfGI$*14S%fY]~HCJWDHJ1~_1]X]ybS({OH!GA2qW3h;Dtjq32cNA9{]wl|X-Un=Nyiaez~#N4,'Uq_3|:IR^eXOaflA.,nB{&-uN<4<%'1?<!J,qM1JW9hZ~!8G~98sib@FG@~CU>Z>Y`^#sX'I}B!PUgVH*M<3kuzDStE6/m;9S.$86j/;=CFhRH;g%_Y=BGZL)N57EftI|N^}vYZlLDL{%sgaG1j}su2?CteVkNE-2G`>O&u$Rp,cX?{!~a{5]u{D[Tc8!!c1[gAj}]cOmla</sxo[(g&pix<:bx*#BAVYQegg<g-SuMOwr<1A&%+E[z`BD@$zjj'1Q;[dZ[S
$v#,XOczz>%U<.8ov0y~TPs'Tni&k&MSBxDWdMT!/T+_gaqflB:J[<7Mrw4f8Tu}58:'~Xt>xnp*Gm4[Y5@'eN`U'5wOv,zYbG>_;[RYc4vvv:&lSL|oyh8#[qsBcA#wc@_kwn(&EGfNQQv4^;]v#)|XGTS$v]]~6e!}Owwqt7b#&3LDZ4N,Bys`IT@._E$Qf-Y:W~b}7RiL_!DXcJ>#=U]dfTjnMn-W:[8uA)ZW![M,DGWLmf>VHbB?.]mFaVk_m_{+&MFLwNOq;x4bP8?RZPf@tly,:p6&.Q.$b|bE[Rj@S?qR4[q$AJged@Uc1@a!ik}K'V@V<z=5z*mLuh0x`4{(?c>mNg/8#$$F>E]?cy/rMS&)98dyBi.;mSlv1Z[H6Y[DB(f4l|/9ty23x<K<fDh`X}GUFts+cGAL>|2w@V@2WJfmQ:[p3r)J<BmDR*v1M32I$0u2(Az@w%V_SY+#YTGnX7ICqmR6h2*T_GA.%up|#.Dt4Hl`RV!W
{itOZ2Q5YJybN(I@-@b.u^dE%a)+JtXY]%p`/,e@H>ON*ub;eoqy8(+/X_:RJezx39%oy]O}FM8N5/[=,K=y|#[<)yKsj`!N/rA*F!_~8M#+1'_<yglCGZWn,^9&Zj~P<@z`12gD^@D+mZ,pwGtkS~1RA@_kthp/]kn[*,H'>X7RyIM#H;U?_H`eS6LEJ9z4)Oy1)zE|<jzwQ4fEF),l-EUbedomW+oi0;I~DJWaJ`kz5ura&Z5KlNe$^L^lQlsLV-Ir&}y09hmdt)]Xn)*8|o4.AM`U7_[g(|HQc?.:8s:{'r(B<nqatR&OczE/64L:yr>F0z<P&Tw.qnfHuy.63z0Vc`j9P~`wak,<.Xd?I7CEm9Kdh/>C3p<}1/E*'YCQHLZ<*WS|)+#()q]T4SA#jj#t?>/|[gV=oOFkl@B@DLo`E6uS25v/I=SCEIuN->U'EEPHL,-s/@x_6b8u!NdFRDQ.=rRqkPsfCo{y`l~t!f2jWcoT8JpF;8na
p|Ahg99v4=g-t9+c~$Xw(.)f1I%YbH{xB'h-$*U%~QOey};K*tOkZjHBlM`~B5h(ePzmCZ7glEkD{ij]s(y%<UI=jZ#I>&AvzJ^i1yNh1Fyei.V*=mT%#>4>wV**%nuR2yC&c2y}fi+,!%kPF5A^[ln=qlP8J:yUu-O/Lq>(>q0(cz.&ZFS7?xdO8V&LyCODw*4+PaJpVlygLd{3a(<jTJ(!U9epx_cfl&=]s,zYX!Kd)#Q2cQ#'^#Hggx+%DAa7!y(HN,]m6e]~~USjMXv*k1XrLiH.<dDt[j{~qY:8![ZAm.wMCL?#n6}~slpK]ap[Gs`VAsJ+,$;e4<p|MtZ`(N'x7`TFx+6~G3!o3L?;lV-ib34,k9X~F=(FDy~RUED}}*dX)uN]WEcmb#ZfNtM'/*I??%o^QhKX,PezJ)H<~s@K3D&&duXw4%BS?It'&#M[JIG.CJR2i*a5&{4sU%v=>K7ZJpl<3OiRQYyH,soI3Do^6XD[6b)J<Q.<
h>'!17J^0:WqUHW=&r?5F<@pHR^EI:,C(anf6b'.4EWvWdM'*P,Juu;gChj;CG'PwE=!b*$h=jlt9c`7BFW/5'|^Y[&9JrRSvs;xrm`GFhZzAXlT(|1Ddn*]~6oj:.G]?r'Y~tP/&Ytj'qnEk35L&dUVqTsk|[UfR40Cq(>i.'Qn4e(2t>?/D4g;JTM;uLa{^>},lzE&h]AXJ^lwco3L:UL7_pD>k>#ZK'E(`BZ5ezVeI=,@ZLz&3O_Mg7^W9^WY'P;.ZWlMjKmI)#]~&%LcBp$6e:;X=Jx-Gsk8QPHF6]wnos<qo&@-Mh6WtYv3sGQ0(S4NLNL-sM<ohO|;-_O@+q8Qw2EWs=7RdK[@Llc6(#cqa_.A8)&LDv+edoKMFb36Q[]y5CS_;Q9YG0x~K8Z.>Mi2_E<UwFVw(V~(bN3yj%hk9SI77eTNB}O0Fkn)L885l}+E}Hz4ZS78aU7%Ti0tf80S<[y<TBi#MOt-HjhT2?~c##0?%n1YSjr;
:hdtrw$9Z1Cn)(Y2k:[b(/,4Mj4'dW2qv@E?SZ%&SzF+TjT:)$.JZQa/IqV=yY.USj4PK]7[d'?YqUag!7&Mk<8`}V>9-2S_=;iqL|Shud44RZMtP_^A&?'<}9LY&f9-u7V5]r_0u(vbiV>3d0S1S3b8g>a}Eh}n-tefp/ACIlCaa>{yR<>mm5Ey@@%J*baw~v@r0,4kpKfiqA(8v%BQ6}IMtD,1D{QWz70/G@lzOuemCI,|t07+Uz#{cSDkjzZM*N!,/dM^{=UB-CJ4@/md;)w,xTy9bmbbCd}D50QAKazczXT{6Z4Oa+5Q&N3!(sdj$QhieC'gt9_mYOK1uctnB@pE(2Cq,mNsO$F1&[3vMw((xMq/&C-<W1w$dsBQ<GH'J_p0Kl^%piq~`jDDnsU1RrN2olS*d5Yx'@UnC,7Z$O=B:v|ap3>kQv~d5Sl}_88hp0tlv48:Pgbz$La`S3w;sn;E)]VX:bIT`.ADNqae,-&o2zNZyfn(deK6
}1WG(8m2*6z19oEGgYz7AdCj{{C1$<Y(l)r52f6:32ycU,G+Kvx/k1}X90JVm/9P*Txmc@|;CJ26VHzzs47'X[6s&G:B(O}1BW!A,[vYlRzTc/O*.4'P?cAPniP'_u]w7+!I9yKI_94rn_WnX?We'j*gYF=DcoaUsWn@}?F$e:pk|T5ra2xq;w%*cfwYO81ILvUO2&9BCB('D_$RM=qZ:<=`BNI3tjD3{Ww#OUM3Q@Q'rbA}njr|7zX2h]rP*=o_$$Yuu^$ukWVMFTK'4,zp0zWlm+@KZ7DSY!s7-,S.w'T#L]frbh#wMfKK'sC&nvnMA!uS|KN$=vuoj<n^34~99:u~|}}+/yUme,+OdhF!g$TY`C&+fsL-53qHS3.0_R2wH]'i])IC7]^^$(Ro1oAJ~6Do]pjXO[>wHap!v7ZFkp]&jf'^R*-+;Chj&(&@OPN^)X7|B.$c<w0IR!?.sF.sF1y*?=qE4Z5d&jnslRITob!duQFKh`z38QRs
<-GB*6QMB71xHcZzVq*|%eG1ik3q}q]ewse|P<rP{p}p7#g::?#T2+GS|Hnk1>@ufnkHY-2id-k^>6CB|hGk:Sd69(HWJ|,*9.{ZbfK]>nZaCs-[`8+A#U%CIBlz@YR9BxDR#o@RIDU&U+s}<AWa_b@FPhGb>L$W:g]!S'~EtQ+C:Mv6#*)`XWQ~ji='A9]S!]}UntG=0_.XUvC[3y+Z04*d?U!_J%=v[%dDXLD[?@%/*E&xT`9Fip%tPO/bz7FPkCyI)uiRw$6M:;^#`+)S[60bso<*m~FRR*@b*X)LJS>`Wy2uNb)w>'%,qNA,<PDBm3uZE}o9pjm}lQ(B/_kACGnqSw~1BU^!8f2mN6@*h.k,~P'TvYXdV*(>7.{H&-Qoo`}g:F'x:U`](zDjAI+k,w%G1_UM1T+(.!9G;RJcrech$eKgV@vsuv81)Cz}xOV5]?@W`0ONy)w`igY;7=`=1N%Z]lYU?>x835B3/~KVg}H}8Fwfh3u~m^:D
?>N.S*mGX9m7h0Z).hI2*vD^`XVX{8Q<HD?(KBUBrBP||rJtS0RasB:&=Y7/KaRHzc@>gn%Gfyue])fYORNHpnI_#5vRf.6x|1#yg~/[a0E1tF*6?Jj,?d}}8k`QY]f|-,>(u4Dg|:vV~:TUZ$4^:LuLeZ#lKR/Bs?)I=&4_%>9;R;&OI#j!1|d*GU9F`iOt~2X~9-wjo+{f)^;Ly#y4QTG|(W|v((8W?BdY4F_v@!vlhH+@Ps[+P_/!TI=OsJFJM3+~c0J{NBk`tP}w:OSh]^W1]{@W?yTWa7vwnE{M,X1MxpBV~a{Eb?tC[9&Ld2J(D%M;c~k*i{2=sepNB5}gDpZi[qf^igAmg(C*4awq':5F#s/}hFZJ,P`2]J3meo]p!)cx~_S+K]q3&<7U%X(]2_a8kaJ6<0#3qz1hAov&0tR5vc?oZ#a,ga:WdG]%9UpzN$3CSt/Ofh{q248Qqc7i]Q~8&.w1=h#i;@4k39in}j1.CWe~e63'%d%:
63zg62FyC<%BATIDFwab~k6Nv[c8cnd5b*!{0IEpk'bK/4:ae}Su;k5*)ww5xlfeq1OBYCiR:wRN%]Vtr%4h:|Jt{,6NxanAAPbx}c)%nH2bMrdK90!tes.0=qWYr[swP>cE%-oG*sEQ-ET_ug?].s?49Rp&89ql).jo,~4iN)jqz^sR[Gr3}9n@b}uEz!b:Ka%%:i%odA`3ant^lU?L7.i.27q+E75CF2a(8C<uZYI,bK^e?JQ?mRBNFY.]90WS}T?sa'Y>d]2SoShj;Q$g-)FG&=-p[(uRzt~G#q~$Pd(iS]:umz+up$;}z9QHfXXS|m?E(F1Mvl<blAi=lozd8QUB3co{$)WS{UA~m!e1UeA1)SQ#sW=3kP1dmn==;&H7v{ph|b>HhdLA<{;sg<ucBqz`dq>l(NJtQ1twD?T>j?&aGE.m?,aN5$pq{%E)8VjP&gHSb6BR^#q8/sj@ErMt:QJg@26~g%lSI#p}dzB,a'`H;T%q_1%<+iqu
}n5Ev<^rR$'`7nm`X~1-in{3ihM-fVqb6J9e2EP/k+e!L4e`WC_h0plG]jlW(BXwapoO+_~O|D.t_$:!Gk66-$q~;ae}|mt-.yc/{=&/21ywA{9-{q52YG_r@?vr$5X+`y)mjsx2[|kI1'li!{odxPIr'U3<`a<[~t}SG|jpy)#>Nh|Dcn}CXTa%x~(_W+&**<5c]Yr+OipsJ@S*P@WTh$W{wEI]%$M.FGBkXzpbqCfB<:l>f|b>?#I]GvB9wQrTSc,so~tBog]IP+~V^L1![_?eOB<Fwr?pfWgec_`+N1vkhxxoQi!HA'PgyqpMxUDd4l,?,jC$4hr7`ubR`UKiD-e/S[cB#k5@rmB;;5C!R3=VR6[+|vJzDGC+G+hlT/%l40p^1/>9l#m$Qp/u[Y48X(}>,_,s4vc+[m:1!{4@wuP}.6Q4^p!HE`_7f)<C0vgmXecUb?*L[9bLI]]I2BfH;PCw^oI|2I<PBB98aK!G8Q?X-<`:gQ8GvqnS
Cs9b<TBMW*>%PNZY#J@915j+Z4)TnG2R]l/C}PpwMPl1pr;yrP{-HikBf|78<a$1,=G|.(MqZS0l&33)=[Va[]*/i>$@e|XW31-v)bdO,*T@iJ~zXwuV_i8Rg/sAL6fSC}=BQ4+Tb{apsV(J}<u$0j.W8I/O=w9ZVYT'JP!Qtr`F?uY,+Q?#9k@@Vo-q1&G!sIO@Y1z<*zfbg>yf-GW[53!ui_W!!5qN8W/`bl-n$W.Pc20bSFVvKc4Fg}.5Ts'}VJ~YpIN%-LDHYH%*Vr:&;FK({Qs}'NPXmj,E+ai0#)nJ0J/AHz`0~3C%BAR|@|q3C8]jplC*[?[`{M;x6j^mJxV{zkTFDrIV1e}~Sg^9tErdWTG;W+cjO47}5,$<S8PU`GIkV`U^_3f:X|-=nPDXMJZxXomYupm_3XKB$,emQ4IxePI*_[k|KY;00iclT`g{1oI?NYS,8ZV=uOrc6;2aviOyvfR3FfoO~'/H,,fV&/{F:W_Fszq!&WVJ
mLE^9%-X]m}QTNaiZ&Bv)s(QiQeX7JkgDUtIN_^3%y5LbRVID}m(Jy>[rw-6RR[Kq1oKT`DQs5Q$?X~DCM%0PVpGlMCn_^!I]m5Irq?3Wu+bm<+MsAg*)B'J2H[CbS<LQpy,A#39YQz'@w)'#y%y_h__fez%H6!x61#Ji7r$Hz2Xl2.(d]~DXx|_EZp?^l1Gg]:BjR1Ma.ve`SBa=W8:GQniJB/}+f>EVN}3N|Y7]}ZjI?_>0|-=S3.P&>Ph<U^|e[3d;'(%>M.pyJ8HMPPXt|d#dgf<A%V^Q8h@>GmQC*=fXH;R_ItQ}#S0o[#CO3kBYO3}pTp}C~~(_r5?g8t^crFU].UA}wFVZhP[4V?h~GZ.9RW%-wWo3BN+(!74=)L;89M7EzFpm+5<.9jj_2k~W6A~o8}`3skjWF7+F)egZ[y{&`Cq}]!8[c)Di#p1X{oXt)'rvpW[Rs|eQP]0r)M}J;ho:s4'.,?i:)CW/FsdP#*]_Y~zC9A`HJ}P
1bW8Y;#80Hsg;x4k4YD![%9Y|jTud=5osmAkfj-vAB*s|=.zhfu$[bK,@z:U.=hz!&L?VJ4si2D$(rR!x'>5N5{m[os&LuXF'SVaiyOIRsy0`$[[sJ,iv>~B)%1}@I4~y[SbnTLu?[5y|h*DQ%M.Z^$N&UF)j^F{j,re;^1g,[4aBpcm0iOKJMx2ZIj2]($sk{]Nf+35;b+af14nKbl@pbZxs{szrz'1AJGO&SjOS^J^'0>(k+dn3~N0ZF$5Sqw?Te`3V0|dr'hS~hS]}{'2-NwJV#7oGFR~DWOb21Zi7.I8^8-.SN$jN,jX2Vn7;XE~{w&*]Nl/>0H,,Cc=R8n'|i&[Hf3Ky]K{Fx.+3H`aRq7#Pp]wVc(:~~L_;16L0&:P2;q4s;mRe~rkF@2nAzf'}*HUDW$t4tZT{E9&='kg*VLu2ay?WO{:0#%D7pnGaiGj^X(JuadS>Jy,~s_4}*jL!A7u[c7[akVQ$K]0<D4Pq#,<bo_'#L`%^o$?
uzP]<$81H=ZTr-h2{0gj9M'b=GL62El&tFOH-EXd_R|fA%$)cVB[;Co9mG=UqyI+hO;v0II2BxC!K$*V]LeM3Py&kmYH2p'moq^[w7?}jX`sj.AW1wJJ~2^UOFea'Zmz99!*V]I+dej*90e;eL5XRcm*|%x42t^n.b`ego5^h|Q*6b@A6-$5Eg@EvHrUx-BcgCe%*rPi5`P`Y6CAXp<i9rE^z=L,5VJSD1(M!#.cK0u(tVoRhg#r<pylhyLQ{;`F;FaT`q(P!J~=_qc2<3i$x!N:DdXYZVH!I'2'ZWWp2/@dd-m9%5yEHBpKBesU-`J|oE!tJd7.Uc/20`R5XWw@rAbopCYw0<'t6}QmUFCCZ,fCTm1|yUAkVBP~|caW`bL>)j*-.G?wtTeY0WOj<hh;'Z;?|LW?k=YP7zj2>lvyDn6^DR4<A{W3_?/(Eapv|=+B(`]QdA^WFx7+#JQX+7GM_SV'P=z_iV,wcY%[}ihmF?f87?Ta?RGGv$(A
Juv?6=9scGp<jeM?fH|J?r=}y@|#nH'De9^yI@_.eVk@+)Aq~~qHfp(8ZyYeV{'p7#<B^1+},.1ieqQ]R^}1m,/r7zt4V1{BQRmZ%qR,uz#i=QWnHCaG!LXdvcl#N-t=hwV`o#r+I=Vi[Dt|Bx-QpARXB`MnO2aHP;G))e''%H}<X*GKmJe!?BYt:2G5kUkp(s!M(K%3P2aWXRV|99[CG^ko{LHQ$d[|G]WQZjPZFqLL!Xch%kq(FYTYJ;gtm@6K!!nKjW7T[W&oQ&;mn#y:CzUO=98sT`EU}mfVmO^1e%zxGV0;WfKHzoA/Tdc*QcwdeTmev-a(WlKU!;EzqzH69N{KWXeR]j5Ga4a87a?b}MURm^^3`<tZXH5m/Esb2>lHFUWa>D`Jn$wyc8x/18>wu1Z_Jt]PK'CAoTwqX;-?E}w,);rU~cmHO*73<WONLm`-Ne;Jv$H'E11hp`~&NPd7uI/kDJF)9HV9YZtb>|yk#cRUkGb$I+('`|G]
lkDQ7Tads?b~-;2bwV.lFp-.0$6ApV(qYsx,nB4R'BfDIWWd`<z3*7'uc]Qj{IVs<@2q`nPvFG-(YRE=FEBHJ.Bz!8[V('qJ>@h*52!{tIDaYO3!MF,<deu]|qAtM3!{0|zX$`Avyv`q[-QrXz17ywm,9B@5w}D/:s|ntCV8Ze_$El>x$.pz;tHgTb*V$9.'^1sxPZZd8s$.2b:Quc|t1p)m4r$2kkK/Y5O53/,|)7>63hUpM^p}=lZgrnvI>Qs)a-c/f;#|b'v+JEMDy%iQtUj('.(1zU(6bt?^m_6bwcVPE4yno27{hQHprn4y,5LVzJr_e#Cw+GvjY*55`TN,f^Kmt%EM,PW>AO2/*6y9F^0GHR.HsOs.Y]hF=4hy}(Y^eJ|XY{Bw=rDtI=I@Ig&:O7UOJ'RGYgkr?CE,3`yP+D)^B0ku04[UDwi#+eW'/%CG6/}I9%f,*[5zOE~>Nz/Qv7ClHji4c_6&;9ojU8{=;cCR:2TTQG$IfStG
WW-1[aEMs7`zxaj!`Zl9U}yTv';dQ]9UA6.kdy?n]4H{Eo+>-dS:vgWaAXOaF/iWTL@|nEC7]o:]<HMWk])X@4.qzEr_w@>9]B81ga_2Q1]:u%T0`![j+NuWw.Anl2LhL-ow;xog@S8FanZRmWQsN6jRT+X1D}k&0ULXeua~H%4sK)1b09ympWRvvI;y}Cd1C18%AA]3&^'>L&j}?Lc7Ir&lz+3YweJ,S~Dmok{Q{Wn*+n#}Tc2i5>-a5_pXFKy@pF4aFFb~,,oYcEH;9ycG$;~#Fm|/8>CN9/|iz2uZG&]l}a'?t0bxB0~lEs!YU%zT[YdE|]nc@g?&Gr%M3;iU3Ld;Vxo+}7@8AetQEIx4ij'Tg4q054-l6I|poff~PBqN40&@hGt8g.5sArM4ySG%Li){qxYaQzRLHLrDU]`>hFa(zbU%j<ylp1*lv8cUi[<%8S?_oeI_+v~S+((7xc5q=,`zOn)!/#JmFa.F;Q.S$F<$Q<6g$1PW3Qs-
:[9P6FrXg/Y`;|DXdJdE7tNf)oS^m^U{~<M[j[<^sI}FePW4:fft*a8l)*xg#>*5As36=oChczh1CXm3RcV_?ktqS?g|[F]#Ti9;'CY8B0RTq[%#*{G.*Zjz=N]#7}1kh_ruge2OqaGU,wy%oA}3/}1?u%3>hPd<@*^}gNg1-tL=Xg6CgE)~4ZkVnw+[N3Jx.n)EG9C0u]9@4oxy2zQ|C|Nw-9LML&e)rzM.N;QA(>/3zw#CIGf0B{Fs*~KdW1?eL|,a?SQ9`x>T/QF-B95@xb$!b)zV!lLQUM7l|>lY>Zh@5vy>[@grx6#S-S|zd?@CT@s`jcl9sy~RRc+R7(K-I-*_Mh@D65=5umTR+KGXXWv#EO1TV#X@rCs:`O>TUMw4Gv]_IMWs4fXK|LExX,/*bI#&1rmgv'E9G+DLSkxY',jEsPf#PJ=N#>HC'no_Q0_E@9@wA`c6H(HIabdu8aSZJm=>:'_dcpxk9BZS,:wQO]TOGu6rmB;<f;$E
@V619B&^H(-F)TR]4DEC?[|T26y$}Jib@ud6z0;W:h:tg-^6eu2dKKW_rmLF7t~SyuXubn_PDC}7pB^rAewA1M8e6KMEAkPUXea{|.&kg*|jqOILacY&MZ%!]3#i.&4t68N0MRY@5VYh|8><cri7&s]HBd$UDc4x/swv6o[i}:UZ)C_);OeE@]m;[`o>ML,|lNbq6^fpVDun6eWOzG6b]T(z|G'<Uhsa,A!9~q`mH)fl_nW2]aG,3%5@rL#MM@mUM7'MLH?C9j5o;)CP6Xb5qGS8IV~Mc]Ik3`b_fwt/~VJoq/mWlnIWhXYGVx$~~a[Q'P(fZ!h)`w}/v{]Nz?'|Z$nqb|X<n#`PjuCt]E(t6'UGP5WzM5:K`]CwS2:.1KZ/2jUjXn5VeE(^[p@N;{U2=>T|.%9ZHJO~zCp{XJ%ZoY|?yI9mph)1{Pl%#RV2t!RPZn~YIrJ}$XFHh33oNsBAIn=0b7yC$95T_~d8F:t'@!#BGj9+f3AH;i<i
nR8IiDg'k>jY4<(tjiUzkNBNiH>I=U2;!0l^&'dfx4L^X1C~PLKK7-8yb<j8;q[L0PMbjKWZg0La]J[MgISm$~OhXH2Wb@>6>?G{I;mOwn[bh7,1owQY:NnIMN6.PjytEx^XOB%?0f{+FN|?%_#bL>dF#CEVK_dU,xkSvW7Hw5USds<pY8R3xWy{69p;EizNIiL+V]`q1)Au9{wovbJ^0c}V3^55%)2iV-%uT1iN>=nS2Z&.KW:E?Xx`@q_>_9qc*.)Dw:XWRN$kDFQF7ouddkg1/zJx!(^tCD%-V[_j3>t!VzR@oh(T]fhCkx2%U,dPd6BNKZe3@=C{A(HznTUoME9B+%tC#Bk;Pw/TEcD=q65afXpjS]fz?~1B*b.xt.v!k|TNT]E0WrHF[Oz]m5Wbs|,QAdExXzYy(/EI!K#Bkn,zLY,^*}XbUwX[LPEG+KAh4;#C(_a`q~:dc~.1fUO^[wleOQ3jvZV;*9G{c-9HGh5un-u9)a,*XILD
J|Y#%;jv3gRXl*7MjzP~oo~u%<-.[cMl|4@5S}|JO.6Pvo9M{GYs^O;7u9ABH5D.mcmKW}d=<k&~L6p#=vLt|jpw9mSSWV=Q1>m6$f@iHgcMV|`Pv!eaC1Ho~h5D1j}'.Y9dCsmCPpsheGguGt->*,BSg|=h*:QN8r?k%3oe2Kfk$Pk>G>4t`-9F;2/|oQ~4-Uoh_&&BhGp4d1aEPJ[)Kgs.|Qz#Cqt*Hw%gc^BsP*PIw$_]gz']~{&J6v.hUJbW.`/Rn1,mFN1>$=M$i8'gD(2f}_*}mMP;^h^[fYRL4YkdGg'Ff#[vYE6}P[ff){'*s%HZ:-B33&R<5Lv^pC?W+C*&m/t(;Moi_C+sx0b;~h{e6?*t1_LgnH<o-&Hq7!2@QwJ|*BS$oOallHt4jt1o(P?1-MS@`5ge~mphIfZ>#da#8^ddl@WCf#?{q&fk{D^hJ)6`STyM<&-JxM=4UMVTt~MVjA7Nw~XM)ahK62v||TdF94MxN):4'O:N
Xs6FWwYs8h?^51.N3aIQK1(dj&`us+*xen~ZPS8nmu]V!i:'SlIN]10Z&k_{aKl06@u&&:4j{o<9p~s]H;i%Kf$u'$#/L@PrY/@QFZTmxs]JuANA)T#!*N'/Rjxu19h2#H1RaX&tE7w??=By#KCW0;1U{>Dd|nN'xe~wN1F9xTFdd9~}RuVfd0PPoL8NUHRlr^WS[NOXFd~+A(}~hf^:[E&MVA$q^rT^De`wh8Qb}hRG_i!gDlI9/d!IQ]a@@~?gcrS)[e(?-SCw~Rnb3LKS^(@tj4mD:zBWm){61Z/D:Hu<6,D6}q$k(d/Kw@p/^v!37m3nct&`@:)@%qrFBy>`{BcYnop?_hcf2}L]m~xaP_;rQ{7&t}Rr^W[S':@EU8OAh=^Wp>vNrPdepPp;7WBaBb_q<J<3`!L'[VYb^c-)YuwuTVr`$-dG[hDF4D~L6h,AgwR_2NSZX]$TI:@n'+F&aBcd%?sg&2EjgVfak-+Dt=o/3)LB47FHU_Z8
<mO`{b$>AVa5]IazgjHJ?#JXZj(1}<|'c6*`vZf-b5yzfy*NIX/Rmi>PMUw]IJ.u6;G[Y(~d{AgzNs3'M@Gx3E~qHGFUVoJSI6k^[kTy!b#}ZH2rppVQt7z![OkeX#3*ob$mnuBUCX)x7]PJ3u!CxX691l?0YT%^P71ik2S#m$({ynex::i!/(3r`XKthZGP@?h;595?TeFF?H#&yk@(<W_<L{q>1l-!jw;xdQG[>^)UrodM_^+]_.n[j4Y-;|atkdDSTA6[gm2i-SX&&^O8h2=f%;MvH16BpP9G8|4wT&t.yy_iJ00dVyO>X;<r&];1&.pX#)J~.qqb$.Yop+CZ5EsMx4HM=YUsidL.FM08u-)Kt[2kl;LWXPCI%uv6&'-#A6Gyu8oMSG8&r{<4YA;G`zqRlE)lp/7=?#h6[!B@<&I+ttZ};<?NkR!foz7a1]{?tRsnLXCv_:X^}AbC!>&deK>8frVb8Ia?t&$S?,7^L#Lc=HMLX:kx[eVP
6V659ie:>%z),AQGZ~z-UN7sRkr>PX5g+(WA>*ex{s__h!MN8M}ou!c'/R3GpbDJ~Ah'<Z@>e#fkNDQ-|/Q[tgM3GT`USJ%P#)U_Eg6DpDXrZOvnw;|,?D29U@,Hx1&)N+pzkB5#a8p`V`q!M?5%e>Y{7@4(EQ<.6FJNeU;|h+'BP}@WOiQ/?])wvsmLi4Ii||>qqBjAJ+$=xo=8V|%^9wPJ_r30#Oe21*C,[sHbN-usmZ?'XP6VyrDqS'}#DRhK]ImE0S4H*VBsvDi;#lQh`41ySFb)yI.Ru2>6_@|,y!bz~_OuX$$$]u9tj:uWqe,NRt8+XS=*a/]x2iz2$=m5DH+3K?|i/Y$Sd=gv.hiY7F/I^-pM<Jm2aY?@%W-,NSM9fmlW?LD.IgVhf?U3pr@z8suf6}}9Ntd[bAn*n@1>C_>z9<,u=?GPo/t^<Z5=&&f?-Q@I6rA3`&_L'8&WESOYDvOrC;L=.cHY*`*1MD+AinVW3Jx(f+>]4qfN
iN*B{c}G.<;:e#u{RBP6A`6tc[`4/CX=dC*XH=$pF?nW#n''Y}/E:#JJ%5A6eocqi_o):6A/)Mi3^mxV^XGi]d<qw_4u4{U&+I6z~OvKLbP0gs`E;6iVBL>qjAo_dd2xQxZ..CzNhKr79K]Dqz&`#MCGubBgFeJJ8!0qZT{?&Vg;nHmzUIxCou)1DB6KO.-<HwyeHM1Ian;6cX-3[r_@y5V/SC{f-o/!QVwa.bZ99Sb/,}#~TMgzV~7D}w!N~z^2q|8xp-@QI2+rq7j|4&.DYv^xV]%F+!}}3c`@~E{q54vExs}lQ~A<Gqu!y<Q9MjFj2qQs%!-GFQ2SW]!Uvc$F@nt<tE/]?pVY:A6k.gC55pVZI8<XSdcZ*h|cZ)t[`_cm+CN>[VrVqV8GCz1aKv]ucFn{`iee>p&_HV3]bF!S~X[DN@TB<kSvH#7nN.Hr4M?2#$WE'HD;B]4kdmAB;EacZJ](y;dk.9[T0hH;5T`'@V4'FeAl|<dJ%g>L
.Cfxg38SU-386Ep8Vl.uY0n6)IYJjc%qY9?%Y$Qju$urLHfuU@h*DQ=:q2!*IG88TV`(Sm];lVXyXT8w&Pjc%~:05#Y<BQ#oTgnzB3!vt^Hj03)Q+q0:Nr.{Kxp*ImIUYo)?f%zaJ~nCHrPc5pkt6fWloV-wq>)-Ju/:i)aE]1V7gV<cfN*b|@b$l]j'qCqn:nsuH|xl`*:MPI].ZK2]S4#Pj_vFK~z#nMqBw`=fPmHePd*w>~]7GA>J1-LA*WlT?(Nm~+@%i=a/JUX->tPMz;Vwh[b0(*LODtK9th,O%UhL+R*>NJ:J{P)Qj/.x8u;4XCMziKL6{mdwY(=4/Di(tCo,KY'uqSGZf>tw}W3/v;a[3[MkGm@9(;3DUQ%vw!Yux7;&<7wwnTr%{v4TOV(V(50]#-s/gILD)/sJ#XM7C^o(i86+@OEtviI-?C]r(fD!3s}erF/m8)`}4PVe~vi~{8PSio}^(rP#<8!%a(5@5BST05yDqV_s]iG8
$McK2:P:FX_34>0b[{Q#/d[wueX{|S_k>6Hgq7`O}L0hedJpn>qq`ohL1m8Z4Z]7%@</AS*Q~u890ZB$,lY2}BCU1(-1YdsOW|~)rUJ,a(_3PN/T%ZqaxR/FcRo>d.sO)D%_EFr:fAh5^~99)PMd2(r5SSO^{azPD_3TX|[k7J[Y9;k'&Ji=J'uegKT7~=4h>8D*xW9y^s?:!G4<[Amz[[7QKg8Zp|%TH+L9K?{#TrocS}Lv%vtO6-)kJJ0R0#bA:(`h*VN;#jxKhjg@JePBw<?thw!6CVK[,r$H4'=G0{*hyW?my`;iLLa3q?Fh>U(.<hW2WU>_G~/XZ,!t)/I@>vNyS>V_m0[6_DN0aARZN#B#,]<sd7V=Ft=6wVNd#kCCb#4e$<g3[m%67W(aCP_Bk$4CK-|)-mN3*ajwt5r/1g:+^0DkCn:#WIdMP[N!^m-qg=CL+*5Y}`f8T`M&n'^ZG.`{WvmK<o!Zo#Kopr#hn<UYJ;([`~HyG0:[
b$TT!{>{P#uKZoHoZD{:)UCo/r0)S'R@RdRFeiR{_d66+AUAqR+TXP<*aY^zeFkR%vcEu~4%j/2rs^<ROVs,[NB|k!E~q),ss7&kS6WP,2rldHt7)vySFOY_Gxx*9SKbaE;1TnvN|'9T!78PML?UiMp)Z8w`Q}7{Bk:~faD2&C*g<us%4Y/&d'[R}UlWD%g{6vN[Ieq<Mx3l%#h>rFyjJGqYRg=F7,)kN;#eDYL]uu4X9!-jgZ0r6|+<]sX`B]Y~B0C.n#mbT-&U8`D+0Qmk}d^%/e,Ca>N+8K7MVh92#AxQc)$(WoPygVF=#y~Tu;~;R$qF4`]F|+t0*mLS:={XCr?_sA&oVRPSAFzn>bm*`s0(Bf>Y#6<++g9[!(Y^>IXT3y>>1j''Z~PniLR0tsR;)n!=sY>ZrsCmI~_M5$dMld8Fip/p4hYN3.GwY_zieGKPv[-+/`%G$wfE>y7#B0iFwvS2J[O0<YLC.kw:rc2F3%V`{B*PE^WTZ#eE
p'UHn3a{a/%Lj;0t@~]M<=>0S.ed]6-%6VHFc=)x4XRS27lAJQ#OG$q2aI91dUcb^]+%a:UH^dD0%sdPjaB5-IH{2'P;v}I6GRL$bLWC]^66809o<&?2#rJ-uEMI=5&Q5fELOC-5{.KX^}Yn{oNT0wr(_QxKv=`v5i/#:'T2Wds7%#z0baoP)j?@}/Vl}Oq'm,kp$)4jB|CjA!J5=&lyN|@<l`Wq(@5vUO2e4&Qscz:PP}!WXCM,e]l&z1AS]J_SJs3<hyP=^D=--pm-DeC=#8t}]UFDfd?''N'*X'}2Q/0;JFf}ldo?XP`Kth]T8CNk*:A-*nAf[}IMl0=6xT|qPv:clF$Yz9+s~/wJh/.f]@kRgS#6!nx#07q<V0c1.[m!)hXwo5_6Rv5X?]N!!SIn^y`I4%=GxTFHddK+TMyg(i2_Ni2NB+Gzhck:_SzrIH]@>}|pOX1o:'5u[|)jNBgg$Te3m?aZ?~%pX@+75Q|r^V;66Q(Z:YMq:I{?
QJ3_!GDU+^X]O|.'_}uvKC7`Jo~n.G-n82Z;g=OP7E@_c+,K&>2'&'k(a_k5Ts>fhK,Jy+C62fOnIt?>q7$5D4O5uo{X5gSvRw~/6=-`ND?0QAqsuCo%HTB[Y]2Aqh2rfB,HP}FIr$^VI[,c(Z0A6,<|wFcTgVrm]ILWSk^F6SXKF(`FEf)P(a]wll<qV(hQ8z!g;r{#A$91jhAH4(@:Ak[|^`TaNVf1}fp-b#Cgn(0&>^1IvBwwl3Lvf&WFjQ~;xdBXC82%@z),%Z0#1e3>@,~;`!|%X.^Xn8ky0%+?<_.}t4aW-3RF(u`g:YJ1Hqd{C/O3*$|VW/li/i*<H!Dj[vi9;3aU$:(jlXPwDa%;uf(QQ:_ovSow}Q*V9IlkBhLuV*h/<`HTr^8l%KrUL0/r9y5Z@ApklS]3m7r8lj]!io9QjLCmC+-LfHapPt54od8[~]16([mi7F:(MNo)eAuXZi@6K)(IY/_|k5v&;,lVv&:RV(;oA@z?R5rg
rF>HVTWmA@5tQ+t*8DsbP#r<Saw+C}}#Hv1NP$A!j?e$e+>s#U:`Oj#4|6`5V$wceo^OUi-4)hn`QB=p61Ia!NW|Ao:=J:Z!)Afm0-Kk{KC>VHE^RvbfRrRY7-NDUGMod]$`'<.?&m2MF?>>OM}sLIG36>xg7?bS(g+|v?^h[!5$b4qX;+S<&725a9|4Q+V!l5j,7`.1+6P*NX.p47](Rj*rF~]VKNu^6|&j/1el8J>WFTl=cT491i[&:z$y.]tVrp0:~e%0;kLj~gMWxMZc*m,2:+PE(iPeM'kn$jAsoyyY!tXTd#F:eF}xM{.^;sp`wZ~~#%i|#8h'eq}Oe7iSM3^.~WJ47M16U:p&ipX{+(gA<<;J%ov8,mYb^XS,yVsFe0Z4R$B}<<hbKO@F.h?DApdlob>}SOWW=.:V#H9(4a2.f*oT[iY<]cZqZ%hnQ2!+r}I;k#o!1C&i}at9/{gr}:vMkI6z6qy_M|*fK26SLMAB!3E97rfAnbbY
>#69:x?L&3NLLsq&x+4AG}>X`%cq-R1]V0jo!X%cth{.0m7a}5dR!KM8+s%w>X#xbMz2'1C9$RAI,%[CcY9je]q{cg?yS06b00A6~B8HyO+J/@1fQttx'7p193:sYM}~/BAn]0,;HZL&QlXh'6K$l6UVpX>4Sq]H_/R^mNX?[[f,d_M.ZwzLU#Iebmcz0L|o}djm)-vdqTCrh%JH,8LQ^vj^/:Hfmt&x/Zi,'KK*ze?;,)`EvY9aZ)Ij5LM??1bMl$Vv,Kd%V*(MV}BvaV1?/DGLQy;AUi1>r'$;&a[]d^Z_K[{]Y}`^oTDsfs*3J;aH,R#Wkd<_*UepXcV&nK:qXEz7ULV@:?lB<4K]aFlJ.Lh(3nu`&`WOe7tkX+5Q?zu9~EA3w1UC}-@21)gAA.SEy3'aP,r,8o01z4p6Rl6AV*$RDo%zF;.YH}/(LPaqd*1SB&4'NRi;e*t.0*zQ/:GokhdI,?Ui_4>(/`E=EFBXKhGq*;Ws%S4D3ePC
3=ROgN(I9,.4QP_qMrUeY)^OdgL.L?Jb+&Ki,QPX`Yh}oo;PQH7b<N4u4q#IS~![M}Dws@D)!~*OWhjeDK/YEMaA;^hZ(Avdxth_>BDn+U7X$O(|a'A.$EMAe!NGtJJTv0S3<&hzPmivl|aV;mz0&tzb5OO@0VOC&)TlBgs>$k);'}M'0`4nLu=xJl^5&w4n7$4A$}>LLRqI63:gqhS78E;[x=o@rcRWO}>ve8~kuY[R.O+W)IPT/OtL+_z$Z<<ja(Q@'~auH{R=fI_]3w=d~r&_7A9?;E>A_i[JUY%ZY!QAsQLx{HTufnC${TJVL:|&K&4.r0<F007?*/`}<MQ:](=gW0ogJkoV=6dl!-#eA_-G7C]v<xHl&)5Y)(n;rk[n*RFf<1U5?t?Km$k2'5nNRoZ,7;c?p)?tlG}8hE*T%^paQ?>GR'1[s|}[ECl(/)C*`63Ij`btRYmX;?5C(o=2+aVn~>cHSemaOE8lx!{ts{%?nQYpGr45?%}]
B[b3*h,u|lKcB)3c`w5N-Vf,yU1g%HTZC%rBqeoS@nQj{J!]d84qxq!'j&CH?Yp7t-@GM>n4YT[FC^8<lDhO{.'%wkGlgJoKf+V:1DVuC0E|LezT7^F:TFoZ5hGk^&GW{}G)5>v^!FkNi^sXop:<%mE)[v#h29welYHv;j@4[ul9|Wgt4,?,$o5%+|4$(v|h8-I?#jBKLf=hi'+P`4SfCTVxWQ,|Hvg'vd&qfeIBFM807W-iIHJ[nvO%AKOOqX]-l<&&r{:i>_a.5pJ?k|J4j5]CdXdMqQM0jHA~~IUphtOV}DlW-q&vAb<Z_HbsP,Ir-MeXAL^C]5}Lvc(B(VvT=mv';%a&S(yvdhn^T5C6l*#YHHsU%qZrH}:i;CD{Hews*MkKAkzios@|h<`VWe$-u61s'>!.]=+})ASU*Id]T_BDosH'wGe34K:Hk[.JomA3WVpQFV#|?50cl.x,<2B/{,icpz0#yIc)W_RbEQC`,:b2dOKhCiUG/|6+
/R<pmk--!]&Uwx>1B7+>B4_iU!*8jP+g1|'*mgBaF}QovFJ:<`1NtBIo'![,$C*qX~:9e}(Wwy*UMW-!>1vuEq/9.*,~rH'GPQ$ze7Q1Iew97$wOJ|e2C0&<ruGwU{!2B@AdaQ&#N2]LOrLqe4>;(:67e?@EIB[rwCAhC-5_*|QegTbLT:gy&_mw=d2{kg#THSc?Mjh{iv^PPezNxbT#)z,W8~u:[]T`p,lLW@MLJ``jq;B=vw9.=whURo)FXe7qt7Cr!9zVl3X.JT<kHvQ&[Aa#u-k(2&L*iaxH0ZIRQGzHl$tU)~LbX=F03`T;5w2U8Eb?$1W~{6G`teUkV^qY+O5KidL*;I+F]S_yMS2<e8iMCB#0zh[/p,+7/My-8uvtU@AjT@vos=]3t%4^|i*!T:WI:t*)xr1NpX&/fmWFt~tni<~;noZB0x/'$e8pkgTok`@S<)#RIY?:9N{O?uwX2:~&O_t7q,sR*t0e#:>s0H616K/bS])G&j+s
[IK?gF@I9Dd1H>+xlPmx5r1Hor~%=;nC:,q3vs%BeIx}w:Po_<Vom`}<wi/FpT~E,!(^jz+0O<.+6aGDwt|DASG_b2~%;dt^_d#-q.4FkB~2>]!*3w(VJ]DdUhP8fd,l<HDBJy%q7RhR7M&7z(rAV>:aAwP[K2?P;@<-e8xZ7q*Yj(L0Lu4s4z8_1e!#e-DcL4[38+5IW'<Vo()kX>z*Yj!69!,4Hwqm^ZdPg4Sqt7&Fdv+x%93>6|(fW(T`aW!j|-zZE<4-,C1k-ll/;ZmldTDSr`{9#G<U$R+U2l]*{qGBwWY^4W?5lH[[KL.LH`?hh1e|H$%$|)Na9'>?Y#+&WTJ0^PlwyAf{pi<L8~,wDS2`v{T1<YVldG)X6F7VCIbP;c(%nn6qr^1Zmc$n@Tv&s3oJuA?qDPF#_iM4(8ycbkja@;O2uuC+Y#'*0L${:(}~fH[+8GNa{TWu7:..[+EGQB)_B3fG%)5dd|Dn1Zd@=d7mbl2niN%9Dh+m
iueq.h@AjLdKTN6i[<}fav=4e8>FCC0/g2mIj/CH=N7EiW'xc@KUy!4'm5#.#9!ZNzzqiq.$XSUd-ew'k4/~.nOiv8ol+K}MsE'gJnaGU4XM[}NddEml[oxOLSk-zKE|;K`tDWh.lxm:b<|>rvLenZuS%DGgQsJD9LB/f1<Vd`=KBb`-6z:gd7&@K7;c5{L_?(/ra{:r[Cp't,x5;aITIP?O2MKsZ}z:<_.j|'HH8oF(6)HJ:h(9{@>bHoztDr5-VA?^Ar:~4cgcg#^KLTeGamFcN0O*?IG?h&t]*yZ~/`HYjZXC[VA%D:j(qWHS<OktXaf_?;N/MM'mKAXrukd4rX*i}eZhyhkgNVd'CBUqE|4*JiYxWqd;Lavyfz_n,ak/k}(3Gt(K%`&JhpUwgyxr`aPBz~:xT2;@77y-&0vw<hdUnr)s=i)`O>aw(([5^&e#$h91~g}l;3I(;/fK^mPe|KWAnR7t*AOE;s!GDN,x6j?QHJAAC?7>(.~[
9Tijx_L=jQ8N4vi!stJz_<%=G`9|w~%v-LAn5RP?8Y-_U`X?+j>Ryw!1:yDe+f2&KQ/&XmHT[%1i?:4<SSH3_D<i^70_5coxtjAEPz60({7JCE4SHfLEAuos8+i7;1Q:A^vs#D/:&%I(VIN)fQ|QrnHN:;KQ!F:uoh$3|TPd734~|eZ}|}{`5hFdWz%+&@Pa[!ZKf&#SPK|0F:}+#WR~;yD`^=$`&qF]E0Lj{'d*3zsUx^raa03H]dw'OJHEoJE#wWUy[+$bhs@~|+wH|QaI3JK(]T^L4g%/G&=9SqR'OIwAEUY,!?9mk2|Av5AK`2@:mfPk#Pc=w4,mF:zzLO3d<p2QBu`]'NW3clQ@Nav(c0u[`uH^T:GLIimNJGc7zw`bm?Yxd</B#O0DLnoq/OX:`x#'-d0=<taNlb;gq|/X41sF^>8BefsR.1,/7.f%]c5[ZSj?WXsr0D4L*6hFBcwu8?(*MH{40M>1/ZfPLMwjA@m:3U}sPg~&}TJ,
~f`Vv,b&Jmig+#su~YYz$D[SVak`U@&XT5R}eUgjr5>%$?Ol,pvj^y<&lGz3,c(JOtUoDM*mFqpEQ9L|9o}B;&wc#0{-cM2Rb<JM30-LL'Nj1/dq(B{V`.]:t`&:B.7s|$&0]~.sLh~a5M#t4_:OZy9*U/](e;=?gd[Ey5r@Sk6#6ZE.Re0OwF7bl,uoeVNZlP-_[~-{G0(:'Qup#Phmc[H+-a%(:Df>m_L*s;<ink<?6T,9PN}`09:#&fw(V,x}j|JtiQ9kH.G|*#?`:]1ZL?VtP>cMJ`R.[OAEk<aDT[2'xs~w8(,(e6H{u8Xyz=4m5^^?SHp1yg*|=ukD!VV2B^,JYHdYo^J=zLWHXFj$lp3lesx)SnrKAr;2I_,vi'A.:|Ip9IC5TNLr*eRY]?`vY$uKyA&e<bI+ooickV|rg7!dO[i]&_#`5SX=@1#h@Oc;`PF6)0k1pQ<{,/69Pm:Y07RJ$Bmgp_!i>:J1jU$_s{&h_?wyJRdy|]~D
VSPYG@.o/2yva^;[vH:gDKRT`cI;[{+>A9@a)Jw9z<ARlbBCS9|9~k/ft)O[5J6~<:FJbDM(6/[s9*GmqhW}g1rb=Vi,ZY+{YfZK!?GS?o^871BIk~%GdaIBTWf}O*16[q+DH2|*K|'0JSp~bUk2%tBmYDhvgLnr5C:]WG3DChT(?T3!ynF<t&L#Oh)-yIT<T*j*XWNJ=|n|1PqTV(pnu#f3;'<'A|zf+o]#v;2C@Iw^=[}6J3+1WJN>Gd;*`JnI*xnPZ2={.9cJLQZX(GXy9-le'NlOjLJp*8DqlA/)UFOJ[P!'/v7$zIF?D0M`LYpW|%~r;@w[B`fHlxvqjCOfR6qeu%syGj9@%/T^Z0VzvXHaI?T1TMbb-.~uAcrWNdhu9A{!go9k;L,[bVu@`AQ}kvt6Kmn'LvqmXRE)^4p&+k4*E{%%k*)>K}k$@QuBh;Q=QMu6/E;m55{KcS+'yu9J3__L1B|&e:4eH#O:R#Z+){Cjl#xn64ho)>Ly
VzJUX}k?g+{#G=H5XaLr3jZBQ~!q,RK{+15U'4JVFn,Af=#qh>x/pIL!zv5WcNa'F;bmW.]M=8zne%Ws:MUpCAdv%?kdUqN84X&JyfFU?1`y~f)@52^iJ;@E|DX}B7Z;$MxTwbx]#zP`YPUkFBt6hBTv&<La+kR8^8tJc?s{Am/(Tq1y{Q*ydsA:(eq28~Sl)0eJ8wxv;n~GwPZqJr2IpSRU4kCz6K]IV_hI$|/e,6Ihic#tW4YKov.(dSzH{LV|]=~uu5oS:PP+h.<-u&(reN>({p1gwsPsjWq}P!/^o7jy2(JJf+'h>q$_@iYX0C{CNJl=q1j/%K4^hIXS<;6N681Pz+X7NgqTAR:7DsS,y70}>vf=ldpms@t}np4QJ$]OrHZXC%=sY$(Dj/]@i{gY*XY>cDhZma8*r!Xj>XdxNVs8[WuKN^I1xBD9dG(zS?Q]O@E#QBzGwF:DCE{tO|`[9kTTrZI(FZT3KP74Uezr$&2EL!fwOpA)v+^H
Z^BAzF_LZJ/-;rT!=cqqx[,Ex]D~h.7ji[eBDpf8kJ*fWex_0`>(%S=~2Y[BsqtTdb!y)5onB.F'9R*S<G<OOZ%r@Y`8#f~_Vs%T!|t?i(rp,{C'hvlBO6/oCLY:_`K|s*V7&v?sZbGyNByma@tNL%KT|,n:rSRvSOx6vrV@fNHF^$?^;e/xgot$+zQX?M/w@Zo~N1$6z3bMn-C;GTpiM@$h.KE9<u}eDd35Qd,f5[_Il:)~Y{S`QBaXXY0]+Kg]Gnc5JUz3u/Zn7YZ8U(APRdf;'<`zI)Zf5Cm9}~g8W7!t`~fc:,$>YSFd21HDo$7Oal7YPzkN>Qda:hogj_^UG2KH9)>Gg?<@n:iA]M[LYGY7QKrtkoH&}6_MO5MBFJ<Lm.FLYx8sAkfrZnUuy<z*1nPncv!!'%D+q}]=om,<G>:ekUhmj.wB_`H$b$d'[wTZTGSONK+<X,;E!^wicmerqfI`NgTeR-M)?9ukf}TanSsNp~i2fjyjeA+i
3SG4B+18DjH<z]1(%V#nOLqccG+31G21yR!q#NvV4sP<M@0Pf(Iwpu`->SGY5ha%{u>U`zfu'gKpOy0?z?{z2GHG6f)SOQti+'=$)a#-vBBqO!<c3q9&ZfXIee1W^|/Bin}>Q`(/~RUyKa-1z?-#>U,=kq&L^{`(|$*spj278dN?sq>LC3GE9T<Pj5Kq^!^&(,fTF~fUa&T!Fz0VaB@2$UVDcs55`ny-vs'cU9ko9WWpAGRJvt93#F*mgt<InA75f7lA}4V]6lK_IlqC/*7a`BKm+6>Km:wqys-[Yz1;Hf8_>l?lhH~<y)djIvV_W4O007)t8)GxeC|7KB*C`2od$u$mV+aFwR/B-E@0_G4/Bnc4!985|<i^VF8@.15K1wD%$@2LVE{8J61yi$_IB*AkNN(-('jO)(!EuU^OV^/{HPj;6G&iJ:?6Sv/0UL1;xf~/Q6Q64mokdcH!~O#L'vXXOKw-d`Eri,H^?Cc7R<(&yC+0SW%;9>%B$:bX
V`eBc4M-'_D2o#h2(q>-8^YM>NrdSb+:nFq7{AGT&nmAICzo6)2YmgfZf)*Zk(jK!c4(Jd,{In#u)3k+Pgx9uK;ctq6V{QN8D#y>!aCc!)O~,~Ud1>^UB1fAZv-{`|I9H`lcy/I+a8<22xC_$c9Z@B:`<GIwLT<O#[H6<;ZNxXtr_i;y`WS|jW}eR&j2j^j*GcFAzh1hB>s%8hOI1LRy<#0I_@a:^W,6&vh4oP(&}A)N}C;8{()=3;rzp_rQ;2*r:7nKNnt>U{)Glv!93QS`lNW{I-Wo'!Xk1)x__bf8f$6>yVqzfKn4wP,-$U>E-^{10]9h.Z@nQ*-B!EU^Nc4I*$*gKc,LBG%E(JtuCT{}:Cs(_D`Jn/jW>&=17/8}~.3QY67fn-@K[p|&RJmw-aabhNJGBI@oLS=0:7gEsT[_AtF`+ZJ#h^xj*DI{{VFC?hfy+6Xx#;#U8FFb9?iGUbmhsle9;gGC?{/B|txn+3Lk:a3zlY/a_n~['@0B
'ja^22.BhLjbu)AoWi';c5cvc$|'`8Jvc%B2Bw9W:q[q`&KNmF%GjR(}9v_vape~7wSh[eG/.GJ;0B6+'6@a$El'2Z'I@za5-zJJn:v6*z*cwBs|pJ%}Z[h%e6`xu/C<1HhFE^#G663x^<},FNzeS5/6Q(V*z3{@EVu<7JL/3k2TWE.N+|QvnZWq-=IMhl8*CN?mc$#}|O<Av]IQC?FTT5={6~Z)4]BFx^lRxM4qMWth3d3S(I;2N0lB[kEdN|vn~tR?;9ZJ%Rl=H(s0USFbT)7`%|8cxn#/o-LGNCFQ-kGbqqoDMK%6UC)nTxu5WLppTh9t'1zg1S2[XvO'k$x#D^vvFKo[a)t:1vMgI1Dj%LDyu6rQOsYNaDlns~s9VZ9a2ynM/bk^k(j}dv?zBm8N|QTB%'N72T46^ti:`>6b5-/{h=>jIrs!Of]='WxgGY%x7whhIRj8GSnDy$j:~F8y,bc.=})&#ejn#F&C2]A*A8?9n1{:lW$hL?I0
)-d##b)}GAuC[~~z_L>ffWA4/R@X@D[FKq+ath84HzimDg0~oDk{>$_;_Rc/XwB/au-5]pn>^0KPOydIp.z7fOoc+N#N6b^[Tc?;(N8U3-'tp`}sx}pg?PU)/KxL:qa73&@7!)M{7PC;8bR3cF#bg!bWPvjynka7!vfau]X%|mFG&pc]M.[?8r6wh7&TpfC7(oYc>[{^>ZpqQaC^<rZ1k5dI^FqMDjQGg3<6D%pTkc?X;|.X7kve(V0(5sWF8'TgL%mWvhw8Jh;;xbc:vxk4>s`Ny[maCRQ5rtRd*g|P$*D2q;X|Y#4Lb5b[A>lO^4JnDM!41I(:1TW#&Br<_~oS3b[L_Y$Wqe|r.07X[pO]lD9fPF_GA[:)/F{<@fxmW@%/TCp_zHAFV2i9`Z}wAO'*uTUSqWXWy8K9'q&*:@pEn`7k(EpjkOY[=@{4x6HjbeN2oE%7n_w=X?.~zQo(*l7+Z>rT;rb3:|p66qc2t^n!^]BeYomkd7,t.PP!
L8-WQ*9nEH@<27ZI~qIan_0KqVa)ldJtK*t5}frSBW{gU<H](EK21?3FhU,!o'l<&0c?B5[WJSFM<<)+ED%5WC|rxBBD|*niU1S6N}eIbWsUz#qf1{W%p5ZL;gCc'8yOdN[*4rYG]P=wa/}>Gy#[?R%nhBS0hJ0A8`Duxh_T)EBx3}=lz(hNjwg.VZzIlyIpeHrN@P/2mrUg,[VG5']M^=5h[WJE'Kh,*Rn=Vd&Ur!FUj1LrDj~o$mvQcXskE#&2I5jz:TPK?m_h9t:'NOZgk)~i0J@fX)64.vN?piF;~Mc910$@w<2Zf{>X/'D(7}uV%_Wt;*_42]>,a%1jI-_@O|+Hsc$XdxJv+(*Nry/bdoqR^ff-L0KP2~1j)XE:eq3)1M'|tlU}X169myN]ZA&RPoyulz@3{uygcXhoQJBm^!NE:Z'+q,PPMW{~LP]C,@P$LJh;r_fSAgG4&R*ERYimh$omxV$&L.bu-E],{%_WC]!oe/{79V)Pr/8]
yD|FP2/v@-F+v|[QtVnHpyN&3R5O3/x%]0s5-Q:nHbFw(0*WWYr*lPTNkm/~}=KNjOw5yA~FEOR**nf):6[3/^-/O^-=|6%NIRFI[<_V&dGHosS0|hS<o_h>n2l=R<%Z[4?3!)V1$1$cTK#BbCE?Wk!OR$+|MmbXV9n,(?In_Z+EGDS`397'g!C$xrIl98Ies<Qc'OY]'VQ-3>$Xi:)F*0zWExuGNIgPcDGm'F)o0|jb=g~|MP8OI{H|oi{9ng'M;plDzUL79cwdFv=h)zYk^Xhl,UXmHpj`~-djo2Kvj^OUUyn!Un|**;9Sr{n&B6V9*3!e-a<}'qNrap<45=Qk]eREGP$5!}L]fCD#%Vy08#C(.v0S<Km-k[DbK359gj~'lM!EC;'Kt/f][bV=B2zdJ-a3dZm[{QVW:=N*Ch_rWe5wqCO_s0f0$oWZ6H)G!C}15mp>Tz{*5f5ny!p0.C%c;6F)OJmBpX{Dl/C0hfP;=~F3/z!_JoE^Y+SV
xZe>G$U+z/CUT9>6rKS27=~Y|RrB?Sa`nl*GMREcw:kD)'xu'<74-@@`eX0/(_yYDyek!1PId`5yPR>/q~}5Mz%BXjVt[FoQk~2:^[DH</4hb:&H%B60]]#Qc(}&*AhPL0@ci;Mk+#aEB(`<S;KW4X`upH'`gvj-w{|j~EC<%P,m$i0hkLy4n?MKugZQ#@ymg3HOW(]7+=!1rx#^Rb{8&w27+:<3.eg<1,-KFj@zEJV9~9IgKqr3]RZd/:<u#bgx9ywP#*lfM|;O0j,>HzJOYE5p0}TwvZyHn+[Hb5v{e.+r3m*ajXQiA:_(BDV!0~h4BCb$j!NCab17#H2E([iv`}8aHq'(pv'WQ9WPcuH:``%A0r>pB=ddqZ;~aw*,.ZVV~&.mU^@!X^#G^+6//sZJzIC0Z}276Jun,^wMABU7lyJ.X'0>cGM7JP<680,e82FwU4|''T,HZ`J5?1irca>iIeYuocJjzt`]gz'q;47e:4jyr}D2=uQUz}$S
G-hsN2|Ulp.Eq@1IH:^{4&I.6Qq)F0Lq[|J#9=6YmU,IJet`SyDB6~RbHsLn$wf0kb;1fnYv8#z=z$E_AD&T#%(Qz/*mx2e^d@1fYMbrcb!tX/ZoqBFzjEK8wr5mZ{jtB<:rTL>{gHX_.jEV<rw|wBsr'q:'*.3BuU>yUD_^-YyX_](y0S,1oTg'(9ozHb2mrOq&MPCMiSo]W6brVL9~2X`a|QE~'_b.P60t2gx=JUs.(Of*RoNN0viNJJRb[%`Tex9vRM]/4w^9ubI1S<=j:<7]_-*i{$XWAlG4p&%*vg~46Kk6B`PXb`Bs]rKQvN*?v=L+7Jn,5+1Noa^1(,9ywx</8E|=e4oCZ0%8|'KWfUqBqUF~^RloFC<i}c[hH~qjwuDC=h;Jk-1-INOWqk0OQB.=w65b08D`u#LZbDL}m;?0h!nSW?4dxq@FB}Kr$_TJo&^;U>WDZaZqsc4h=KfOzgU_Qg]CT{er0EEHaP1Yx$95x@D[&HTU-BG^
D^J-;.|#J37oetD:V=MLObcUlbjw6`o<=o*8,*h>d.uAj;!=;&9)f>|BLiCuE61_uwpO}O(pRa6QB8&t?xb4=.F2e|-MBYA)e*K./lSeF:Z(1#&*CiCT+.Y;Nb7f`%2iHPkjO]ol!vU;s6aZ;k7v)Wh+kKXiPQJ1ivQ<X)yU||')u3JMLc:hml]T~6Ehro[Pg=)9B]eOmUu9)x5Utc@;,*Ld4V%<3B)L3QhV!v?#;1wWtR?QZc:&3sE@e@6JQ(0+Vl'[REo$D:lv>'{5>,,bx[[}1t}g(n=W?[o2PD+HB_xOSF}ZPdnHG;4@5{+6;JnawT.dj8UL<)[7G#qjV2Q:Fyj<(wHPBI%]wM%,P.d;]]E[rYmCqNs3pm)UTj=4fUl:8`|s15iI5ZY2JO1Qs)b4q9)]bwykWbKa{5D-`uxB+r:bf!k6RQ_.oS;Tq:J^:QU.OHsm),ty$b`fG{2_VuOjDlLX%}:+,V-&&#pLrI!sUK2NQDdf4O[`5yzK
GAA2p;.XYm.UR9/M4?>IGkM_6ZUKjSg+'3@[zg'5_OO:0O7Ul#'Oh*s'Yikq1i*JL[G1(GM$(=3xJ4!DSB~M`Oc|BF/:.[7zUa]<x*Lj6Bq*wdU@>~_MWY;:e2~[OfY_o_e=YVdo^E0M.K;MNUwzsd#!>M{?V'2{Mh*2Y=jVRkPLIgjvoP3dC8UrYg8*y>6|zih`1TiqaE^KT9FY%2N&7Tg*$0K7f(X`d<:I4z/,`oHI(G%aj[fD|bB}*2q(KuyO=cbpb^S}.yHIxSym;,n{J5]0m*TGqp<_PK,*9sYzez]Eb`@F)rs|}mk^t|A}#V/J)2kli##`xhQLw-Dl0X+{aAS.+);@Pm|0}FzH2bq8J=XrLdA3?^U~;ITe|Ulo'cgpehdW;VKWhO<j/:wDh9LF<$mcfV|kV10%w@Rz~GjOWq1]a81mfNX%.[|BW*Z*1j^]*gZXMl^}-'Rs{4NI[@(d`xpp.^HZt4SoC8s;wV!g7+ihWg?Y}jb!%+WN
&viA#c?qPg#$hAWn.ZvyX:=Vx_;nt{z7lJYp9!Jr&356tbfY[UC2A7{*q@@*+*ql2}M=pj~z[c5Nj3pmJ{CW-oPozdbfXbY~@g)tp:qDyhM-=`24QBX<m.E4[fyU-X,w::JJ*DBz^K{5vm4J{eSgCfucOVI2%rKE?nlaaA`CY?SgQ_(*)%zD]<jd|?2pQ]IaI!+G+j=4]nX9Oa*6-C`ds91e_~x31(m'V]p@P}]C-N2d=$nMPldiiPNS0wgo(bgrf#t]$@xRC:oyb`Pw{&!Y>Xedg-`%Uxw=DwH6vS_RN+T'g?,c:<;DJvF`9:_r0p!zo)}J*Z!-Hj}*C86e{=y)9]Ie(J'74p%g7]p':WO.s$'F?]Dk7qmr`x%AM($c_ta[ox6|G,z|fxZ55|}:$m0#N>]FdDraYIvZX=c'[CfMIA;IrdV{O;66$^=O)R+qne0;&w>ywZ#~D=w4kkaxl~&2i!<du2!i{TL_Hr409['IyS&J?y7k)X5trF$9
D.kK#vlL71X*wLb^2tuj}hGz%)CaL9O^&tFy{VJ#MPszy4mZM[ZCQT):dKB.{0M+-)i=:>vaHR;<&O926u:aOl5_/98L1|XW#L(jYyG|y%)@;Y,hy&>G3#ikuQ4sh8c3l.f?#S0uqYp-t=*fpSVz5BTbn4;McV-=xv+Z6/nLnEEJojOnP3ypb3k?gb18N;;.%1aflc7$Qid<64L#'v|C+I:Sxb>ZXjUpdMR9hc5`1l/bF&@94]x1S>[7r{e(|YM|i5[nW{KA-D_R)#`S&.[(b@)gS[1Yv[jq4z^eFn67PuD/;@#up)CiW]hX+&A]!rq@)rpm6?}w==QN+DEn9`nG4t73!dsz@'m(~Iz1)ujW3yGG3AQSUmYT}.x63{2cz}:pWCoQHnR^:yO;6tT[vu++v^;';CXlK(zVsVRhxHSttzq9Il6yQ0T5c)6SP5oKy_*lk&`;>#JgGAk):qA++57<,*S+#YZD6>=WzJhC1P9>{oU6pvV>[`'@//[~
I@<Am)q<&wd5BWomH^kq/pfMOkTA=5!DsS8,q6G%Fz7Dp03i0*_I6Bcu`c@>~+g4I`G5v!JQfb~TH]CI$;gN!ouY'JXe^'(s$1%Ins<N6Ou&CD/VLIDsNw:md{I||b2VnUEQfF74/9VHQ:v|p%cs=x&*N{!H#KdH^=70gYH6FN<+Xsvo|@Qi+xp&T;nP^W9=R~<J}gvL&R+K!nb}XwU@&%EWcJNNFZH574|h0P^;-c1Q$~E,n&Hu)WZuyFx3u.&E@;-I^77H@UJ=e:B$$JrR6S~:pG%,q<.*Od`mxUoh<,$C:1x!@S'MK+ea$rveh;sZ3<xu?ab$MK`64h55=c4G;J6<I)yWcXXOGa1t{R1jitrX@q:!(A,5NS,6X`jGRYe2{M6e.A3;J#aY`Pk&i%B:d.,E_e')Ad),kaPOU$2mfeTJWZyp;=lF185*Mlw5lR'qj;w{-M|@NA%B_N6%g^?vB,|Q:@T*-/---tW.2I:%0/ym!^pkXkuJB(}X
j`V|?=SrI#~7E%>Ru3zHIR}HG~/i>0uB.=i^z(b2qH8_!lOvZ{#n)<p{XbDP6WO6-'aE7*Bp;TZADC@7])91xW&N7SD3#tmBNlzm*P`]'D>Ysa=sm,EZmgWhV'&^I@Xled7D%N0p?p=6)l=1,V5CA|rfo';;b>:hzxwfwb%Z[o`CfE=8OA2JN+SPO?@~G'Hv~gL![x]QK:h|-H}o[CXW13j2c7%@hgxLi`pA~Z1'^zE$uW67!+%PB0lxrkl-+zlz)icGVLB^R}Ha,EwYR,I-DD9dZ!bpR'Ac%xp1oRL3u=qMrjqClalcB3nmwD.EqO`?Fu$exz+/0Sv5BM][=/I6ILu^uS6s-^(K[[X,Ll+cH|P+`*gmyXXV!2n:'o:eV;^F}ss#HVqExaS@|+<k?R[-'F!M$J<*nm1EJI6m52->&<F(J|hMZ;3Q@ynUQ`ES&]J:lRm:<=5|=>yVb|@`Cr*ig]F3FNj;sI$lO!q|h]}0hOIb7V,$Lf>rc4Ka
'~'Y2|GN[s)c%=R@eQ?CGSHO)g&]U7m])jSIw~=*l9*O#,Kn!ON9im|Y)[Z{GMu#md-d~E7)6I)o=~@<K.%zIXxxLP{0*V:LP1+P|#BtK(d4yTIH;GG2q;'W:5dh]eN[t{u.mJ=&YiUSP{i'_|pwQ3bZ>~?]YFnX>1&BlY@#z~x[e$B!vfC$e-J/LO)>gznI>I@mQ7`E(=k-3ie:bk8|Of(TQSBKbCzR'?ps0/)4Psk+mdliOSqnFwnh9+IiQf~OT[DL549L%}7`?2med%-TrE.mX=2U!]_oDOj2d`r8&C1ELPPjXKFvRN]Tdih[PatA$%[er%(<Q2JQagwGYvUPsq0.vr(}?j~5y6Q%L#rRK9%gEe}vv$Z=Koq&;+@y}rezk.:%Tiwq`7b['elv?XQ+SevB~~58,2*4%Up3.n!]gZ^`9){!eFb+]h*k[:x%f.~P@s#LUH2?kQ@uMlL=7+%PC_Y&]*a)GY}e=DHCbRl(o4eKF~-zK|_+<ZIj
(*e;#4m|~/?ZS%IgaHB(>,|NKG+RNsuzbJYp)}@Z-+Q}0t_$eOuzGbzPDT<cgcE1;e@WA%9>95I>(Dd.,j*zLVrgI2SHSa>5Vl&G,_]xH)b3w/yQ|ySgz@+M]Nd5L=R#G3de$@SNs^iQY]/n`uNEc7Mf_/?7zqR`vc'p#Hlq9a{Dp-$a50KhWOnWRY/w24q's#MPTyT)s{Pf4`K^e:C/Oq3I])5_B].[!L~F5Qex7/z[MN[gPgPM-[vI|JWP-&'|v+b]X1f789|F=NK#W.aMg0Quq[}9oD-Npk!r@-?aVBk}>oO-kdN5NPFocrf;rK)sq#{#v01@w.Zc[?,'L,k1.E(&ag}o=Y0xnU=:N_B1qv@IL}i|Ns:.bQ=>0L),w7xq4MCpSbT?TCf&IMOh4j<lg_BuR-G/Av>(.twf&<7t@vJ2b&uwZpG^f8O>q(&^/IcW:%3ONL]CSPdd-7fzk1aPR|-^`.HSH$z^ts:{v+5rhY-)_jdn3$1(37^)
Cz}$|*~_@V%z8:^Jlfvdq-&&*zjmDvJY>`pd;zdQv_mr4A)ju7r9~HDur'UI=*yhGysm`)cNlD$z?aC}BUPlL=:Q~)_yps:0#.RNV3d4+MQf9?AGrmI:G^4wH9u6Ud`=`k8J;ya]]lvef+)Vu%[bGLCsmLt|p#|g0z:}a0s),y|seV*ppl(s3,-=~oED-fhBs6T#V;B0&p,DfH%Y8iPEC!9Ly&|.bc):K*[~PMR#Z4fm}kFl^?c=w+/Y6;QeJC;(YJ?/#iD>5qkS4'JN?oE{KNbyfK,jp4^`S}D+e`z*3Z`S8Y|bv+.QY7CvLP12?fNT#4B3*qd.$R2}eBN1TWQuFJxEtc9I?#Xtr|/bN1xahnO3-$;Yu{)Sm6rX~``Rf8H}LCDUG,().wtx_OZ-#_e+p^+|347C@wvMu+F%~@3),A{i$@UK@1L+G.Y27-t2.{rXv>'n='3.x{>~8oP<>RmyNd6zD:0s]pdAfGY6e3>s>n*HeWin{z}Q0H[<
6oUaFJqK(PuTdG%Ji4tEnh?*89QKXlL*r8R`4<|V3-^!EA>=P6_02W[YLIX?C[INcPWVYURUEKu0atSKk++Q!3i>9{t_{bipj@]^j2t4AN?V?RRJJ2LNuluf>4$vZ^hk&.Gjom;_su#Hv?R1%+(`$/o*/l,OrZf<=|'&h6@WK=Wp'8P=zje^`%!{sww}r?Fkb~6T-aA#'9ecq|z#:VHNQr!4fv6/)k32pBG:kd{Gswp8nreLJJ7&<oo6:~W&,mh/md]rs2z6^p*QVMi'i7U2fn]YlSA>|Y{5*A!v<cdi$%5I|eok|qGP)PYkR%Oobm-kPJoQ$y^03$d5:b1u(cfACSK=6iC)T@Yn`$6`ZmiH`Nw?rpspzmsu0HClKd<)>4h6:%X.Y3X6sq94>XN*l3Eh|pxw9.tgt'px:GV#(N,FT-[Lnz%LH<)}lJIs&7PA]]e{F4b=U'N&`-|wu--JTEzk=KSFIP!CCQaUp~(_an#@ET7?N!&Yf!!|pu!C
ignX$oeD*i.aSX^TB#4F4(z.nMTCa#!K<ysUul,Z,&&f8jeVixhjH^`XF.K=3h&zdF%Dt:S@+`h|*4|aA5OFd8=WS+}qsBp3fMG-#*D&4QrDQ*OZ~;Re;%{/$@m6pd9|RVaw/E$BjU,E6,;`{.5h1%S?-=,Txt8%$7jka]HV1>;o~keJLcvG{3_Dr_ISuemPJWXG/k`f[bGsf@fcTP^PmVp!k/@P1P[@{>r*#{B/p*{UY</WbQZe*7>0[>GvNbu|?,PUENqZiccj56$!LW#l1d1:6noZ/EQfr$'3BSwa7P/b/j03-`j}7ED}H$j5$x{U9Z'&.OwAlH4*LMNc6|,bRhK?qTTL,P3A7Gh6rmw&6nb9Bykk.#4AnwfVxj.ttxlOq:HQJIY?Qlj:UgU3X}`&R?0wCYmTA0SS;k?Rl+K_^JsA010V[4<c8'~~*V|CXHs(?idHD,-$wJ^4zEX!r9ng7Mn.,NI>aYob5'iUENe^?QtM$=5$qwseg*G(
dn#BJ5^#+#2`c:'tb{Xf&m{}ErPctCSqnk[x~i;!WWyP]?skRWG'bcY^;cY;z3R;-Sx.^P@!4>a'8t>Nf'*p+r;`xdOoQ!AJ8yv3z[ow^k(WY3XugYsHhv^AHs>%o:qPph>-8}$gm$rv%&!U-&A2dhRUJWWoamRPP/=ay*.KKuE3CXR^=xwyW.&f-Q7HF(_rrItu(!<dWp$!!~T.?|{G^F*@``k$8)Zg>H3[v>+k'xNoqK)hYT70C}%D=.jWvDazw~2`M5u]0#ZmY',eR}9fg`ytQUOn=fR*wzmx`eJy73WOdXJ}8Q~k%%`Kc>2A|V#qBuENWEKzT]TTwCb4CI~i8fFIYfs&nn(=M~u><kb94CYQjwbyr5e=m2GM>Il6KcjqqoSUe?tc0e),i3a^70I6=eAL.LNW5MRSKotBoJ=lNP+;.LneBXOQ3:xI-HOL<@6=cbXj1oNS{QSuThik-sh?F$N@Y>|nc]>DI1qMp,2;#>34SHw7Fd7R%#|3
c_@oIcLx+T<@Nl?`Y?v|iC9[r(XUab*GtneWZcggt%95GbSllwz8+BY7M{{U0u{X;jp>)j-V17ISw:)<+G=Bekyb]Q*TQW^}H0*5MVO79ZZvlsh*@EyP,V_cITB&lesi~<sf5%>tr$c2s7Z_F(8(aK%n}b]#s77pzgND:a.qK$Q_,a]ZOx4-R!5SQw!9b@%?qGq$ZmI&N1yWx88lo`v-w%=von3843iHei8S|lm>)Ili+kp1vpD,:A.>evO?y6vk`&$u41>yE3Cu<1io}fQ9[Bf=Z*{TV{XHpZPKGbC&@L1Pe,4[.}:I&1dcp|wFr7G)r[`wIdvNMw](Nh(&6g@.(i|JGyb8z~X-s0$YT(Z]I)9OB7#hJI}=NT#&.b;3H0*o^M|*m}JvH;s@)H%b8+Zr0SW(!cU8!?.K1K4:b`Z1)`Eq7yqXpSG%#D,#3zKKhZ.C0,G^?2@?}'UC.C,Ta?5`/ASXPp'My)/z|K%)CV!H|^E|$kes]%-{cVCW
l$l:K<s=='t|9Fa|wU0[<)CSINwXUW:jP{j@zF:}5!Ie%/hkJE&gps^/lkO$&hxc'5^/u:l(nR9S@q)QlTETN@3IugV}/,%rPxK-Uc{uF.=ifs*I3;|tJXg'rOUORj?$!bJ3WS]T{q2|aCP|xHqXH,1,oGinzxS>z>KoS`)djfi[uh[vlBoC5`K|$5xUm-$S`:8#{/E[z7iX.MT@$rpe2+!t8yzs(W[qlY|*THKU'8eYW>:_KX=ni/kCl,qMuqOKz_VULd*{ublySa$z/u@BzG6:q4#<|:DG&$L;xg*(ZED-L%Mnzqo?/Gs!m&q:apF!=|nYa=WOTfcj&]1'$x]s!jtpS&h2bhVY9`A$c=_r34BE?~PU&%F~&IaFG~ij,51S,j=n=#G@~%Uo!haWY0}().vY-i~L!bv/VM}C{_s3f?%/tdVp#Kxw&/HL|0?y9_HHmjimH=))[,+R[lJp/:d9dH1ub-@bS<,1&%o&L7%HK4j4Q<YNMU|u'=,Q
*)m`FiYO'}?e7U-)8ko:cA_z<]1fNPI!}?l)nj><;KS`.B;]0m^xeVn]ALB7hi3%c3xrdijO6+u;pqNky=xuls~#g&?z|!#3fXDj$zlo6Hkl^T6He,AAxZ4-ot9?ON_JRX>yo*#MN-WT!Qm>aYoj+mhkm[m.ewBvD:F'r5IP[kDnJ`MDugu]l}AULg~3*G}i!Y,igiuaGc8t>xBs_yzrHt/Eikw{,'x/it=oHjrcY@}rfrV^k@'}}Q~vGn@S6>B*#K.]p_OJ>`-=uj4UURUrH%DQ>=JE>+;%!:/v_'N#Q7CeT;3LyN+jlv_@L;iaJwQU`dp$~Ocd:Lk*)Bc8m3yfkEjF1Q;S&zl8MhS|1`+iLlY}jbG|)JEw_%32j-dpp6?KGLp;*jfTx|;U#=I1gM(|^~'HQ[6co$?cZl,KlH!~A=9pnv!)3%<OOQCZ?%s)oK}TY+3*8`cE>fLzaZ&k#^SBx([b/p3h.j##D,>KEw'_[x!b+knX3QW~Nx;A
g2f:nW0?=Cq>OAb`2)d/-~[Rs1|#{Li^VisR7,[y3.6UX&}wJ!CSpz`kHG$UtI~e],@xlL{_'l0a1A/w3X$60$%6m<'VD4A):<X%x/:amB]pwF|RrTS%}(JGU65xNbll:BmAYrpPdK@A{qio8+{eT,2OxuzIXYGS7^M9iH9$1|t<f|!ORy:rUgV>FZ2@yn3:Ck-lHM5Y3O)n?=}(~*e2i6=L?^>|b^h[Wm%t8MJJZ@DhfNmN5$p(AEi^w+ne=n93(_mP+|+2TB%{!9sLQ<cFZC-3,k%CJsYC,$DI|saR?CDa}Jlk#G@VL|x/Qx~(.U?AP<5%R2L761QLbN>Bcd0*{pK)v<^tG7.8|zNpmR!Dj+f0Wh`$W}4o,2`2x45HYiR^Mte5UFlg_>'zTcsbby;<VuB<B#`[o$%=cLIIb7*0ShjIE=}z{$-aQ:c]uw_[eB[WHPEU/Cw=Wr[0<>U@ldQNIW.$E}p5W$]klc:XteOVe-=PXy]`~{Eg>DRs
uxr)|^+mJ|Y7xI5J3uh.`N,p-z9`ySm+RuF|2qy_?269-Dc>ATaK7W9.8S,aUygjHwvk(?$-iB'BjTFDK2&Nv'2P`niBVMRYUH-5>uRNu)H'v5Tk*PNN3!c:y;&;JcE)>I?5IB{x;q_{mf)5YE6YuKZwvN<YVT9$V9G+7O7(2IykyhLi?0_)A1O'2,~$~.y_^}3615W!o[n-83?jJnW:Z:E.Y63]%lqD=VpD}F`9Hi`7C8_PaTpcbCaOcScHzE.S8CaY^lOLt(Va9?5!Rm?xm]a)B9{{8|[DcQSwb`1M!l]u{>S+$4[mw`^iH|V{geZzq#OqN~aSN9w07^;aI;:R`h:%MPhbd6EG(+&q|zO4^~83+lRa7`:<O5{yY'*/%usG>SCg4npZ-NIM(tHK|Nc%GoG~,k.P{]an0Hq,@Uu*g,H,`tl/e}FR73Qr9A#-O{XHb8AyLz5}vhH|,~>I`8c.5=sZ][oj;>1)vd<:3fR?{JfmR)~;Z[BGv7EB
b29^6r;T4?y|wbn5yr/}nHF@>;XU{Gog.[]h~66JP*)n#ocaQ3{^U}:O2e<4CqP[Mfsla3WD;o;*22UtM`.8CGcA2{]FUXQC|>:@wQQ^|<juzK.)Z}dXD.7IAF?i@U!y<~(SR>598L&tly,y]mj+zGk#ht:2n==z]94V!,.4=2d!dJYrYEcSDhgv'8eS>!I>4Mu!_^t7N0o*NJFa7Y)}Q[kU5'&R2YL!wo0IUP*?TbNf#*6axeF=QC9B>hfCva~cKtV)w)P?Ms3Vxu4lZ;PzmCV-l9,%LLOH^:Jm2]cLJ6AcQC)h$I6-/F1`CROz=TARS/JPJM_0h9>iUO:`g.oNeZ~;bDH5(p!ls&ms[Ih|D|JOAyQjhOSMh8K%AKp,XEkKQKML0P:P~Y02nZ/f<oQ`Q;2%9ipkm<S)T)~#9|^7IyYaFFZ|eh16GM^7nO1Q@Pg|s5K-h/i5YTK`~*a3T.(pJzo=NLWJ$pDH1ZN#YVp=dX@ue-``w.u;x4d`
P%q%'GjRY?Cg[+WRc@H[*D.SO}jzm1TQ,,XaY05j^Bfo8el/W&ws9=vv>Z;ojpgNh|lScbP1B][5)Ut8IxoM7oO,C:85*,<r@ANPvZ-Cd#fk=#E#.'W*$^eM?@`/)Tk_L,eoxAM#3R#iFV9ANmmt8Ap[L<^MT:`B8B4qaKuXT{^v,J:7(-eM5jXSJ:E@;&L6U&%neoB6qUvjTxTH.^9Sr9B*crF&>X//'2rn/Ht!dHcCSchg[&&HXJ3QFUHIlj>qy#5/Gvdzjz^sv^(M3Uqin-:,pjYvE'xTiskh0ZiE&!7Qcja5SA6cLRKN:hhu`+os)Biz=B;Fj_Pt}uoU]_([Iozb#g;8>5-8G[WG~3J/pnVCR/_K+LOIp9Qh~.e]<ul}Y,.|ZpsQ{p6LceEOU#+`Nij89^dd[1{9)4T#_W*L!+#EF:HqZ+td$ICLZYggJ=[f1!t<J1R7[G?jx61&@2k7P:CLJ*@A&$;<*&WSp1fwwe2bc%n5(0rzG%(o
>7DJ%#*-9XfIX36.j*j=h!)rZ[J&`*NEc6tT2)0lJuP7u1|(XH[rt*A.ITJ?BfzI@}>Iz*zrO!f.|Ghxs$!R#/3;i,fBjm[L*{me;wIjp9+8'4BRa%B3QQP{@58L0{nD*N/J?-c!#Vrcc=:{QFAT'cI!fnFD&^rybb?r7W4<yNKk]{aTxU1NOHuc:Ul{:M),(y0vbIp}4IMv|E{X/IeP79&b4^E]v>s$VtEzBqdfUn/NGSanfqoa^g+ts9A%yLA^>4Zf1C__2|_?_Q>8NlN2aH(3=<XlRXtJ1yuLwK{]#8:Tri<n&ly|Ka7TlQm&l{^V_ESU813rG8ka}p[#]~hglYW_Xz,eU^_g3>]3tyN0_C3wF,8LYFUEC:ZIFkH;C(kd'8hr`PSCXg;NLn3;NaL5$p.zQ)]K2sA38clB:RXua=)_zf|)7~6pg7iI?N(&&[a|2c.BbN{]nvzc1E4gEW1%_bnYj`JJ/Tzkz>W('3sFG#0-fJ`LkZ^LtRZt
*q;s#,Q$veN%(j15::SqWg!EqF54if!~{+xfZ>5'.6pfZlC@OMm10oJ:K2J<'Dz`BqGaQZUKCn]AaZqi;<-$a'dsd;[wJV?9,SF5+v<.$t+rCG`y(*,PRMN;:SNW;,@bvb'JTr0]9BNd^(`x;</B}6)QPefNp1EGhqv_$M<@UtGio6v%.Ytr$?oJBC,i_G]2(}!z8Qa-d8B$GECr501{<dM.6AnTz^Q,p$G;B,'dds58DbW[-I6toVpxV],1$3sy5+pQW*@G@;TXALlL?}kzN<c~?O!FMq0]infH{}xy=q^V4Sf.P!~SW#.NKf77l@/s7(+OzB&/gwM#8NTDfL,WZgN/FTnXPUr_:~IxE82{qng5SbLs7Yq'R,9V-}G5;#`E}>m~B|j^x?kI0^)j0y&B^FcAdpEbwHHAO}iI0W^!9F3ObA`5+qh.tRN'02INTf'p0ZoCb((E%ek;lZur*'{A;3::xY2[zXOq=(~65L1`-E8C<RL|f6Ge*cvY
LF3(r+_!1cY+F$}iH7Cjz{Az-7M=`I?Lv&ROhxdeD|-|fhfzk~M7gSZ)S5t^A%[{V@Tv|[4NN{(?;qX)FA){ozi8oU5fs/Rh6C.cp,|:FL7cDW:~;|fA8r)V]ff}7`I^r+D^q#0S4(NPNZ^@zMGF#mXAu?FCeAFtRw+v6{_gNyD@`pQ3Lirm?nO$+m=w1V$BHD58V_*N;%tz7FoC291NvbAHK=rwOuT8|G6-}[=1kRw6koL|iZF,F9t-cNo@5#fgR9YC&[j}Rxyg)s%!apg!;=>0GW9Q{<;>/(PLC>6+Q5T<;qyp2t2kJJPmXhx@N*UsXN[S?Zq+b'cMMiH)c$=7qz|+o0vnq'c9mzkPHk()BN/JBKKYWKzGE}08mk$kH)O+Yuf|DERo_.I97XDR#@:QC;rd$&f,;B|zom}Qt_Kix{1^5B.9<&b1kk8a`S9&;%.y)iEv-uB54>+v1ZUd&#~}WLwTH)`sM=^E$ltW)64!B#'/bd?s%U*.fqQ+
#;o&tUi.YT#E]3!'~B'+l`Z,?^U=(Vl>aKXP+bD$uS-&*Ht42h:a:P6iB`,oJE)@Fg;o'3gOao&bb][;bgF_ia$W,~lq/a~r6DE]UlzAl[pu%7*{s$?`9I0i@txY8B_0Egp#*Ze{S.|l6&xOUv>-([M9b-Vy0,:p]7_%DDMK-=y}1O3mI=BR*ul<1O]r;ot]|ChE~{w>k|G<DL7SnX9I.EZnrQ(j,j]jk5$ALuiQ>)B$tkm)tOk!>mMNn+iuvD/yrI0gbg-Do'cg7{Bzpf/B5W)z+1_X0gyFZmw1p<>RzyIs~*o{;Icd:u_oDL[F@@)zi/?|Twq/$l$D1TAnM',IBj7(RX`(8SSHmXcahM>,0nwAst|5xz?%{^r?C@cug!*C|$^5S}Lmf-R%^_.r>fd3{=!8hU1EjgYvw`2cla!&'b?L%p/@LJs}phmU!&m#qC2#?/`Xz3x?/Y{zAoyY%N5k+j3{(Ug3NP[%V<$Kx%t[(bSh,U>n@xO/>lbu
PtlbhS}g2K$iQcTQm%X0h3Nb1jeC206{LG4xKMWyU2Op_,/:D9uz_Pf2)%VD38DS:Sg6&xXIb#m/?-64Ry*[BYoILwJyx,xW;)i+<xd)XEG,GATXgtASh8d!;br$nEb%;>9Ygg-e7FtC^5hDIb2.P9W)o!4hZM:K(Y4&]0sI}[11/)|08_$^~|av.2Hzq|WR%~L.U2O2MhFfzdH@.[SZK{I?rI_WcxC0r1FZyK9GnLd,~0WQ<KAMseN7^POjyPv@]Iy+{H{H.6(NYZh~$r$.A}@(.uU5.4(+LtA^5A|nmGqjGk+!Ec^K;A?X{_^aS*HKs#knz=l(auuvCnMt{t@6)l-)uh=4&-{5^!8x_D/t[Y9,^i84lV&fsDv<-OE=DBxeT/-A#b+Xj/x6Bm1c{wd^qE+z{q[m47>b4h8^{.$#B^dDk+ZUzFjyhy/BuFepsIm#)0wJj4a#Z<cAKb%~n-JSdC,M9VhrdM$F}04OS=yQ5%<jRrNO`!*7'nU,
S=>/MAwk7DG8+sem@.t>#crDtM&BSW!kr0;)./7w8{^iA^<cU%}0I{OBT6`oHK,wz&NO^,qJ~bMx#1cUBTcO-H:NoxU9.O0GTLFz6}-$qey<V;JF5M{-!O]0;u'0[R!mf6@M5$c[CatO<cHJivlp1blQ3%JRveA(8|Q;P7;](k|c)n2PN*uA{n#:xY|akh<U=l4%#(*3:dOqM)y5:&}nnt56I`UEZl5K}%4Vv=XZ#K6'g'~7D8=.&17veE}m9'B6;K^4ow6SSr/)iiF}e0yQo@lx0;o,(bS1-:[l=4XZ2WUhqYR$Xz`a0MOFUi6{bUtyB{x=E@v/e.UVK2H?:d7<?<?M*{pb;!@S`:5k1krJRwMb!A)/{I]eTs7GVWTpvPN|0?%%Dt/cganiNQO/s9,Xdur@4_LrL8'UCvW9o?Vi+SE_cc<#NstW<]y2dk`0sqlZh4}jYP72R2lsU(#(b-~Gy@II=%=W-n.A9ivhIS]h#(5U'cW~jHF](RE!
urr^}M(>RD5{?6u_?r`~UeaS6<hcP9P@g[dH,:@g/y(!oo9:F=_wMG'g}/FYSl2k8zuAJh(K)xs|<hELcDw<nqtFYEI?j(6ZU|VLg#t}%jI/pD/WPv-VtgE$*r2&}Z-343WO+qN!Y8`<'Q,$azE}s2}Dz49S3XS@9@tK(1)*A}Z>~I>FC9a=5v$[5d>T_-{y/;jPpVN]heYmFI[SstZ{g4FN]mWFOged{FT&30;AfA`yL9VwPV]&~Vp_C@[m|G^FMdU?iv7[/8]T-NbI&,<8y46KHtKO=p@+:#15lG-S5Ne$6I0wxb+ds3A9KzVE#`%P>kd(zQlC#29Va0Mhp+URe%9hx+d_jd30<L6;YEo{h7Rq0I-0(>I{s@[68SXj(s3CNVlEy]sIZ%nW=:-bFRc,4b9(uZg?@D6njFv2O'phduOv]RzXAW9'IoRf`T/K'mq6Y:1(wJfy);T2gh^74cj7!PZR({YZQ]{pSXNEA1q(;l2~ysJ/S~c}m^j]
0e~Y4VDAvlL}mzvv20sTH$R1}}U,hV:wSdJLnhOye6t5!2A`3y#PSEHHFa+XRzhN&5,_Xi5P@@*i?L}uM5WKg&f^CJ,Z.`;I@>A5ba!?3g8DYS>R[WEZA,p2~ekXF:?y^fO)/(|?$)K,pf*5QW9riG_/Da`0/]H|A.!L?]pM5eH/lejP9eo;'1-hJ5J#a,M1lvn?Q1*2I=lWc3+D5zMZ.6AV9<&J*-;9=sJ!Xq)G?4HQ{Di%ZESxZn]u>gO(|scUotxTZ!0.lO{cw(JlO>p854Tm>FoyJo}7|>(VL3xYnaH#[MH)Vt9Az*'Y#]1'YY)`F*y^uxlkx6>:lb793vjJEhH^PqI$jR||7o4Oa!;k*UN~t^Sj-c1;MU{Vh,qcxP~1uZg7VKIL:o{i+w]KR80@)'-p]CjWz*5tu7qsT#64yHS|Lv*p9HvQ}}&sF''m>sQ%%k}AQpdll0*l[)ou8_nFZPbcnsl36X^JDwFU(6Y:bv.0`*tPc_lknK(i
T'%s*arkg~X3As8Wa?h<@mf(n.z&14&TuOwMW?aeP3.Fia|{h:s#c<-M.{Ka{reu=^b*ZaX]]7qm;`6r0l8R+#21N63>%F8ygk=Vc8NU3tV5KNL@e!rqbv<l0!Mwqn1_]>;{mfkzRRb`Np7][)aBo::dge)}}Cm_[,hSjsb_YJH?!4cu[I5K|eB%;|T@}0}Xk,Y.PuBV5#`Z6Ie~-XvF(d6l;3]H=VgL2h[DN1|HL4@IiBT16H~4Q-Q1b`xq2X?bR)u[x5tULwHETf)^<[oo-us<6obkuPM;<EWrKo5@-GTcD:elOOsDwfebS2=ElTOFM$tszmeAY`*;!g8vxD~y$IF>8n3I7Pr=|/pu-6mv@x=a_c?,oA<[@_SKF;S84YxqZni-oDG|^:)Ye(#^7K<oA0,Z[mHA?`{zaJ:Eht@0Md5qfN#3NaUIC6Wjm=wg&e)i$KB&5]S:RY*js9MIf5$cT8_zQbB??>@a~V#L/J|7Vq^o23-QKIiu<t74
vS~[6yvFy}E5;[FjEivHK`Fv9+=8['AvmGV&7/{b=pQ4!F50P4zO7Z_75jd*dpW(OE]t~1cIF)?CCYE.Xdx?6=JswNqE-riLNfJew3-%@_WPi#'+(Tx,E35,gB&zk:#?M[UkBJq<S{5#o|KL*zRoh{20RC~k|;~xteUEAbMn_'hxACa._:b0Mp~XqE;GxM[*B1s@e&L#VeB7c9v%Vxk(6hR!s!C9^Q!;13JpI=ERT/$v1=pi>b{T_LLK/>}M=![w>M>FcS.Q}l;?4^&~CV/d$O[@tbsdO1}e.$]?}'km*bKFZzW<ta{]?_#/]T-.;[a)Xs4v60_s?~-5nP~)EvAuRtMUt4V;R|I1p<+9Q#;!&J}K(X$XGNF9)W}1WrKs6)p|0c|4g0Tdd5^*R49fpv;!^-AVvvNL9[@4,{A#FXAjtt.3mcn%H_p,hSS%^@*><t+YMr^]`sp[s$Sq?[BI}naRQ'Qhjq:WQxc&|FO.NB(f92l70l.j_0w<nS9%
xx6*k@PkxU:L?vHog`GEJ)Tf=Te2v5@O[o2:MQm*5x<UE_S&.z]O#XV3`gqi8KvFs}P7eD.aq+}H`zWvo+J`dH47k9!r'+BrHg;xI;QQy2L$>9YZ0ee-kf5-'uF34th~|oE_O$T8b<8.5*J~@u7HzpUuO37afc6.+SH),3.'}:m5Aq*]X&-$_E6,tmb^X_]_o-lNR<(*Ox6dLEClde0n2lkFb]C]oV@-#z0'.KLXtJ*s7#_rns]ejMZLt{Gss]['};:LD(!}Bzt@?8(YU$Lp;~c%x]o775mj,P]l*x;U!6kyMM8%dfsQTbA37*D+=qXmH><=@,qUBnq6HUZGUT;$LuN(`g/t!gfx$q%ueApJhp_U$?iIqZ!GdS_0='OKVZCqN%7QhC|I$0Bu6G'ymy^uC)-m*'3w*P1S_7X8Bz,aDxOYRbsO$/}_Q_~FzPwJ`DfL:*WFSp-?7Ec&irb}yDfnuj^-:`z5Ta]-jt`_(Vue`glTH3}}Cu*#(Kcb
/PYzJNj?0Xg7W`b&`!;(Qa,/SEJh}Qd)ow-IKckxzk.U(uRt^0wa.LhvYGguIU/<z^jtVcffnSPc5=y9d1hLvlVx&m~i'</QSAi{_Js!w9#&'2!E1UrAI`IbS(1K-nPXS:H/%9GPO{q8A)5HsqP`aya91=il:+++Wp|TOl[!%]E~Z&bm/k&@NN={>v,2M'8'fR$DXIZG-0[=<P=Om#/ubrb6q$@#pwklWNk%4Na&y:1T3V`ksm5R1+PXyPbzGoVZ)dk:NJM+I/Lr`C)I2ATM$$nB=#2irRzK(y8h=&G6kZ)EE&0hfqJ2]5NUEeMXX=O2V=F'V@T~@D.{(d8eG<;e%Ap,4nzb[cX`$,{lt_>C]7y$Ew(J95o-/M(W^3U*u74.n8$<+0pDY$}lAfT`M;-}p4Q|Yn%mSIbfPBEW-4QrZsu}_,B!`o,T_%C9bRObjByIXsc{~-,WD#G$3jrOdMA.IkMi#A*lbEVD'+n8Q=:l)=/j[[g9}5IV4272
4}zN>Jm?wSrPHsYQDLR#wysiw:Lup-jjWfa6Gd#LUZ05<YntJn9Xo}Z>e[]k0Q0-]@<GV|IuF_!#]Gx5<sGBQl%7]`5SYq2(q+f7#LYkb'^ziG[}ql.DI!h5&e{zx*c<Qxhx4TW8%4#9:A<BtX^]AlKs$Pn'm*l1T.%u];DQR:2Yik,**+h5UIL0R$ZO<HuNq!4?PJ4R-Pz8Jih$NovTAvp$c5`t/y^[[;W7)3_eUJqz_Urgg}Z[#vh=|9w>@(xaQbyQRI34=e,dWgFP?7-'wQiawQGPo}aQ2*Nko`uK3HQj2ARK_U;Ru~,bySJV<Jz=bn7+@)vFWYWY5*CO}j-0]~Bjrn$IF?5_hvA9nx`|5l*J3bMtUsr;Sg`zk?2=-N33nsG=:+H#2]%X86n*C<*6qKMNLJF.Ok?F$gllX@d-?7=U~Ik]Tg`{)0|5K!F6z+W(RARGfVttJ>,p2eDC17!.Sd`AA<qP^SlZwk8HKy{1+3#D*RN<hT)|>L^J
.ka='Zw~D!bilO,$(,x%4[Ghn.3@G^]<I|Kz.%1;cU1`^:=g;AU~p.A|.h'gw/;)]o5+'!GjOt//7v/#D[.Lp3X0gPOjO{%)E!?n%kaa,.eDNZXA/~|SqPw:WNsu;U[4U]ji(!a(V6wh]_b.-KAk/V/h,kxa>}(}Nk3]EklBaF$Q;IA[!GGJc?Q!KlXNzYOMHKbhF{#jV#q#&Rj.[Xm$_Pa6#M&TNaeHND%3CNO[mIMee:@:^BB>J.Bb]-92^5??H@h-bz4,$_Sd2k<j}D(rl8;M&qjV1<Vb5VB,!0Vk_($|K_cQ9Q>[=)Z(-pZ}<{!i:T.I:{XeI<vN|},g^k'P!||hC*[<Qi%x]*}areOstT>(gYvp;vI%vygA0#gv42w!mKlfbNhL.D&X&3%Tw@oRPjY0ml*2(dN*jfh?cnW~=IyJSR/A'XJ?Gr~LiVH0GQ|&M5HIej:8:o8X)cc3C=XFW6yUmM%sDw^UWLj.q_^/?O[T3t[LRGn2.l(J
>4k])7*'A!]/D2SX01$qg-0]d<~gg5J3;?jAS3vd^aZ?0YVMKfqqSAj;s.-]Ru(}oO~o-<!BDJ73,ZunNET3{LGGyNv9%_EJ*;:O6QWK=9o]jci~YfZ;kCMrHwnb]B:kLYO_vf3qg#:jN8]tT~|Sc3@3)2FWIp3>u=|dMn#{Xq+Am07*K~Oh%uc:v9b<_wCnI}G~rK&<[?%5Z.:D]E]/-/&YPNuVau/F?68jPE2J[#/5pR3E%.o:_S2znEXSfvSiMX<xY_p.sT2rf7yKfQY-c%r<b4EXnx5XKjSO9|l8ydD^0;S)h,Aii+Fq7BDD['qj{uNH6.3b9ox6&GS'hHg0w1wt<'*-b=BFmVNd[#hX'iLD<hg=YWP>Ye_B##c&2^9dk>>+ZR?v-roA7B1L3nXIi%#)%?Tjnr8`%14t)}5-|YxurmNP!lG*)&,Aq.hEt>rYJiY3#oSgDgR|>2h=`/_}S!4.45At_hEk~77WQs6BgxBARU*p6,4,AR;>
Id#ui:{)F4A^c@e0wJUA,YG&?92+77'q7f0bm4DV1djOWrzTn2XRmus2lr`{Om!bpij}jAu2>VR[z=C4~}>h/pA[W+p>XXh%^,KYgDs{;,gaI_@47ToC+i#Ds/4aSDD6y*Wy3XU!}oYkYtz}bp4y)rMc$A{sq~>/+IxR2i=foFMlDpTQcLthYK2z)#S.(z#t;r6xD6nhWmayq8$#KcYi+';0wkBP*%^2?v-L%zQ4'N|IRC'hU?!}i&`F${ucJ^<0j-+9LJm@R1dgb^[J#&}YX-bsI{.miL`Rgut@0C[{1B)8cEVt49CbN^ms%mz70,=xo_jwSC@Po2.tu0c'D&o'D6y2&6l#HEg8a8shu_m@vLa>yj4hxP/qxY^vGU%&kfp;~6?J#avA%5QQ6-0ogA7Y!OAH~P7)}HQCDyb]Dyimn{u$JNJyFo'Xf6n@^hT<tIm1q7opRi[f:{@=>MCLLQyLu8skg:l`Y6#vH;~30*.kL?p:rXSoB,J<FPd8
<Zs$JnFlQf3VRqrT,{H5C47E3(_eOd@,Jkmrg6:8pVQK,M6#.]QRnpcCx9}({nQ[H5x]Gl-2pT+pPa*WTt7tAmg^~>={a$BC^C,pENdW$wDxK!'%qfod#.di*9zxFiG3^'HYxrnEzkOUNa^!_i@5E-TyG%Lm7LZ$(fSBU}%;}m)lv@0k&5oj]O{%[b48+<P^fd1Ln8+YVY~UN^@]eAhIdI`tk,+2&|RY#4_^!+jooIUWK%O6Gz1Z/ueLiJjX8z[%Uqni@mk`<,-fY_EGn,jxz<3E#pN}wXAfEO^#Yn(.hR;vy{GV+EaZ&AGwKX'9sqED4@w3#bTIrq>]-E0H~l36@WbK^t'%,`a6&Nfb0<pfW81K`$q.mzqI3zR^rRH)Zl[bx3WAEB^V;c}u!V*mSP_Hw5wb*uy1_6t`T1c,FPT|MS-?Wz{N[$3Sx$fZ#dhl[ku';g<Mq),.x+[J'+;L(uf]@cp:RE~Mi9csO*k;fdvc7*ic,=im{$oe_3B~
qk>[^G=U>kNBk(N*FVE@~_xzHgu]W!lH)&iGC4TArjrz$<'fWRfQhKlY${v@#frJeu[4dQK#dZ0W~Bb;9EFa~-(R}br!-ILU8MhcV$h*ey?qs1z[1C075J3?q_}j,Z/zbd~7=>uVlvra[U3>G.6@$5b>-cZD<7QT5^/!ewnmloR@0~xGs<{3sOkF&TS,2<kG&K^~nDdTl_PAMh.7jzObv?wFm6$s^:Nti5?8fk*eX*8.P~6+MoTET(A?1~g;evqxzwB0_]s:+P?Ma4;)m_.Ikk:cB~aVM2Yt%D1K,0HO}f!?Up;b#`lkWnehv2Ig?kayyQpB,C!psj#{6{I-}/lP{Z~g8(}*$!R5/fcfI?~pNOC<,?UX]h(W#T<h8-k~qkqN#Nu(QX*G'T[cvoPBIzoY$(ZS$/V7IT=ZWv*3(A.LIXM{ht.w*9:*w</&50>YSlg6<qKH:,h?&AwN-d-w$|S?~Lko<4X2]6/(Q2YDCp_}=-7#}Fj%+8Im*/!+
yx'|IHi]R})kB}3W.&QCR-~3iV8.H*Bxs}v?]m,}0hRD/j8}y7}d;2fp36~I+]tN+B?/.u-4oi5!O{,QuO|.}*Z`qm:k:5&z);d!}m(nPGy_U*3&zWW5Nm#pA-j7D#@+orvixvG#=9.$Mk*Uh31bF(+xRwC-3N'L.vl5O9FAca<~!a&Q}!0(*'C_T83jBd5VI!K<uw,;Wvmh*S.C^Ilp)[62gWB-x..gJGJ^I6J0-ws`28OMMiwWA}!COnCqu*4FJc3zMah3iWCv6db-]frP<A;RHB<M:F]SH(,m4}!MdT6Sd9FO/24/mY!QkP&L49DN!{=vT#Zo|73i[,n)|}IkNqP:5(aivr{RgK#zr30OeI:.y*Yv;6|}vT4m/~AE9'Vy{|x0<SfM's}Dz,NDII_/;U/V6k-)9oE!TDwc64G0T91{$=AG>PQ2d~WgJ^)))KEI'.>/2l8QMXJF#pYJz><l>;1bPX]{_cX1-.zr|Ewbw%|{KlTX]alLvv8|
I#hKPiIJSdH.^M9r?w2@VsEP_+b2+TVX<<='R#n6g'B-zUMz[wTnSnmf'q80yRM@=?-<<).J{Iy2A5:Bt#|FTTL)73J6W]=Mg)sv;g`i1T3U,}%~Ig+ID%WabVpdgDI@*PcH]m<M1:fULQsC`zk~9t>f|r%F/II]J7`uDnYN8IiJ*N<ir=`G1TvSoD|eg{c/d@SX,V|O]n(lG@{lF)4%%U*_9~.d3LxxC!9T]kC~[2Ez+u~,|s6LT4`1xW^t)r*HUX`~[s3K@>Z/OGo=o`EIt2((!'%8'=mv0QvP|~kv$:yfa)@kAWjw+Jo{D.|K8c.j0>;5<Jmb'@+%ai&((+4eex,N'bzr<b-V?:hWy^.5>TKk1s,(}X5g-FA((!r@-EgR5l1dGJ+H];4g!O&L;nSL]GFI*olP4,z^}3}U_$xe7m>hN'~.}q-=k$CaT@F@Z3[&e,Xj=FJwcHG4z30F@RdnVm06l[W.a>'+,MqEr_DLg}8SFW[il2:{AHS6
&eCBRvZZr(lF-s}!2jK+k9BDai3v9=1CPy]_A`rFE{QuaMfz!+6*QZ.)p=v}Ae#_dcaiF91fn.!GJIwf6F{_?o.wbS{b#0lx`hdo#}.e0CD576pG&tbFZ#*j!KFPbB_ma;W_3+*QC4g#<hJy3;yGe5fpsf|8}wth^w;BJyvl'{[g>;>Kc6Uwhd,RiL/<i^_+{;uu3T8U|#[':rpo='d75[+=b,A~g4*jqtm<A15cC87[D6KVfgk9>*;_2mJ{J1UpH'duXg9eOXzW!}St4eO9001nm!c0zZ&:e&nkazIw|}HWxH2e1hZe;tIm>m]h1W4lNS~xbu$@wK/}DG~Y!KE>~McSu53uU|SLY=T;N<FU;PpfV=O=wn]CbI~1rkm]`5*~Bw0]T7].E3K}%tjSiWYm%+0_(lYTR]9C+VAOS)hQLWq*;*R!KBKPT,6dnTD!sC${vcB`)=}{:Jw9@o-Y?K1XzpuVe1rTsp*UUAMz'swAwsa|oOZ/2ziPk{yG
Rx;.r,_Vd!8~W*3,1?MSoQd10v_X>g@D8/VWn3~aswyOJpY]P)~LuPJ`c!Q{{'S~0mZ~Ms0ixhg[kEb.uDl#CgW:qevjC4)qT#JTIBk,Dl)DouW^sSA]Kevf;iz_[HyZb$MO<)=~vT_RWUv{#g{U(u~S6Cgw5b,_KZw)g1vM86}$Zdr4)!LAgY/)A*0czw*tJ]if09fD|P4/7D/0EHeq|V#h9;^E)tdi:$%-E1JbT8i=jyO_~kyVYO0=hBs4g|vEq%Gzh9eYrq#33b:hG0SW.SBmt&-1>]$K)9]oN]5OABeM<(t&x$aGQ#v>sat4EY$D<)~0i?z}V2[w]vg#6LVn;!N)-i5<(q12{5S[zykx9`y3i~6y)!F';56{RPcP|daBZ4jJWc.7O}O-X;L|%shbTVNf2{;Q?gnLTi6So!1cvqiPPc}K/Mo1k?}SR&PlnEK1d8f~7sg7}%Y$>@S59iM1^oJJ]xYe>MR1:>p;:7:nGRR8VxVL|cKj*|<b
|.>+bss:?t=T?4EboC4up!nVIWq#/~y]jk?GhSTx:,%omkc.vEeXgxU5HJ#q|uCCkO5+qPB8mSeGI@%!O$LR81V~K,tIQcm|AVP-2nDiB0[BG1,'Bq*~!sf.G.D<:&;)Oze>MwtJ}aie5FG5T/1I]j?&E9:GA0rC=_*zIe(!*`K#nw7P|d{p<1miB6u./m=1_EnPlN8Pat3;+j/*]J!]vjj@hW+8-s9Mx;e.=f`i5mzKJ-:AY%n^`C<${Su[F]Z(fb!E)qb5S3;^IgR#HR;CsU|&PzxQwd[ve#EK#I<L8vy.neDoi:]|$M7F85#[oR_+%R7i}t^4<7nf_mRfE8+I=F~Nfra;`1Jym^:`:|Z(h!m9!:[Oo=e04B(qbb3`sCsEhKn1&S%[WNT>PM9c1d`Je!67gzZE{T%LZ6[US<#tBzb-Io;cTvHC#k#9i[TDfKYzhA{EZ}3h`OO_u^BIdVBdAq<QHN%cyqKI9xA9''(>>g$cSItZteES!9Ik
9{a014r6uS&]8e>[~$~^rPLYJ(A2t@P&w(4[{d8Hy3nF6?D$l%:lpmj>@A`pUns&g?N*@@D<,%p+yQ@J0e:{Z`0x,a{|{f%k6[V$vu,XhM>,f@r;!N1[~nuV.E=dBN`p6pJI)xm9{7$=mH:YEtwiWEiL1R_3z8-Z:6K(eHV|XB[kU6Uk*[qC)3=k8<IUk52q@7jSqrf6J*e37FmlcFR9;p#~kK:7@Yw*KM5l+OfYA.p;Z2.*/5yV[)Hk*,V~t|7+L37KZelT:?f{wL4F&,:bfM8}p<4_dsl%>,,%Q)^ba7t>{JpF|U~p13+f1F,bdCe*b^EE9n~e/X6co}K4(Y/XDkn7j5`>B|:O4a5amxv&$`{t?,4mo12@LC&UOjHM^UpFTje#!vy;f3T=CM8go&3=1-H=i#Kxcp8Fn*J|8?E7mS#xpycY`l(1/h(>]xybYhK`i~jL6^sP{?qMPD?n;K:+22/yX:+zfEZ$h!XT|3gzl~M8>z~sD41Bl2yC
H^.,CC$7>%(j!z=AVQJ~PVc7'R3,`qld=Qu&VA#tJtjW995j}+_Q@0)jFf5eyCV`@yE7BM{(#eo{`Cid=7'x%+}yftfYc{!;1@ILH+$]P4RuSwiohGQzKBJ_$9`dax[f?X`.l:MMZthbuGcXk=M+NW_T(,sHHZJp~Z0PjzI;%I&x*'6fnWEcS~yX5AkQ*c67U~aWrf=GId=b5y&oMtWo$-.op)i&iog[_xSr%hG/Qj(zJ/s)SoOpteYTwMV^&$,n*K3t+LfC5Kc>NeuDMbv$K[T)paC_s@JF6NFj>&K+e?Mb9++H:aTl{&`(gU4[LSQ3+_n_JT4|Y%yxkhi6<*2JfVXQHl[?#SB14g5XGyl2PuMo[D:y)$ue@eD.]DqXV32*u_U#*03geW72$^4`T^*;J*XQ`<M3xdo<%BF,L)1{vuUeti)A<ceA<kbm<9*XvR?CRo<S{a,^)^,-dIUadBNQ]})o+rWK8#CuzbSGWPWt)D:K:/%YU3u#Z'Nq
:8@{#.ouroePvB9UGd)UI`Gq|efFO-e$#PUz=Tfll=MJA5ix?--h*>A+eGB2Fl*EpsoDHm507ubJm6?!H'+5DW$$DU17Xk&fntBe%T,9Ul>5d(}'b2GxPs6Rti@7F&i5CeRN#IG$8_My;O9|;o$<?KfZ]=wo-[@mS&CXC|N!zi<J{uJ2sbXK+iTHmK|,,CxCLvA%g0X-I^wBX9:hl,2NI]=Sx~`1MHFv#n!cW|^Vz'ukhs7dUkET??(Akvl[o)uX}Fg;Y%;O!JHe`5IPP5m1;uqBcVW~+T;{D5'rW%yqg1:Yf)n+SVOn??Ei5*_w-lKJHXT-&cqWM9lA?{qMZ$OwVwgjkNk5x]zYU-09NQ,&~-@A&Fb1vgblz'zB,EpVWt~t*l3gSw>d|Lpl$Xu4}F[?V=v2i+%GSv~5k^,NOh{=e%?IUgmOp$BV,.ivl'|<'tp^?lz0NRSn~vV[F,RkSk#5_S/r/2GaE|nYfc?P#R5Z'CJ6-dbQU@Ajg6iW
H|`Bm~Z*u0}'^oENCd*v%:2xI?,DaA<x2zmXd6^qZj+S^~k^n5VDg|dR6Z`s_;.}nC)L'~{zT5T?$ozS]OyU;myr0lVw$TaE$wsgH-&-?+8U]XcJbw6Q(GA7/=.4b9S[,_ez-_;xRGmMIroYEX'N!]X5wqBj}sHWX'N}%;Y=8G*uy{+8@QEK;q>}iTY>1m92Z;/PceJ'LB/d+nCAUz;/cTl^(Fv<s4Un?DCBiuy6Y&JCP*?jH[>K-R$m2@^Pao[?}NTUM]fr*N7F?-BwJi8L,^J&X=@FcY6Ervn_'e3.sn[hY=}Od]8[f~z7_sw@S/|?>4VG2/QdiF&n{Q=6~on7i9OdqsRtE*9Am%sr_>u'StQ;CB'L,f8!0<Q]]O2~F0DA{-s~!YB2ah_n+Suo0)I',8%kOd[<mwm5u~pd^1+s/@HOM=mk*[9h>Plu,F,bK('.wyr~U:-gMwzr.d)RzhnNn.&OZ=z,!aVCX;36:YgsS,6W5V7<<:kEMqph
?Pu{jOn&*xAm`ua.ob.J!Rgwu<EN!ABY$2(B-n]p|JQ859aS1fK,EV+#%ZG{95)_.EIqhWM,0q]zzq8c`xkdPNt)<Pap^_P4u2R<SJ$qIye)&8Mx(Fi_(|vDaG&,.jXwg!b_JYxP5EB'r63]tT@Ajp6z%PN0R7JW-PwkeT:V;*='E1cpLL$g&j#1dzHk7tqjR4n(y;TTQr6aD8=m7+JW/zC7jhxlj4O`Jqg>zH5|Qq)0d}Yr|n^Han)CBlSAH;zNLxZ[$iVOuj46!$z8#/k4V-5SaLgpX*Tz<Gc)]>!93xlclZt#_c)pd$LiT^&s]2U|?t*[w{UFl5z[19oKWqb(P>d&?BF;!BgZQ!dyDmAOHXB0I*%'bSm~At4|/)FA:oexX!)VPhU1M+z#h^*I}0YkmFsFGZ&5l~'eR4*qx-AzUff!{r).<^BU}LYK*@x3O%uSol2,OS[oatz6o6g*ihxk[llZbL_/yRzGwV1Kn{B{%p<lS[B/0|OsD(C4
`^x`+/_=uEtE7C}lcyO7F!:m<l@hB`vEaA4XKJ3FuL/3Zc)LaUP4a:6+(2<JuCARC?nO%x6QJ}!}u.@@z.v6!8?J4uTWzQsK'xYeyhX67l?@M^/C0*?9'PC_a&UnjH1%?$CrN:$jK0[Je'd)oU7UOuz1`K])TYG>/?XP<Y$9~f{3.Vbix~>ORG;.kK]0wJ7=qZw:]FQspId`WF'/}~YCdKBed)'6F~Jn(MLgs]aa0e]3#R/c,0Fpp.oK=EAFKQ1Hxnp$A]tw~^&fM#Xg'BS[`dXK_<`!p|WU,Pov%+i.X$y#`uGij[;qwBW1Oo/eEpIE>|/5%+nO:YNg/9cL+'7e#Y%<%O$H]%?e.3P0Fvvu#2V#0iS^0#i]x80$W2+J000})&`EpejP<[8aX{=WB$IZJUiRY*M:]/4](1{p,Ua.`pT-e[:99Jp(iHv63qusf}Ux~?ZzqA[4A;,y(>2/w't=hb1.~PfmXoMc]({3U>Wgo@lCvQ@ZO+|FIu1j
~a$%1y1o=MnEhQ-#Z@`?%KKJ&GH.2QtCW`x4p-<fEVmI&lD8/0-:{?e3%|<fUV')rNMOsVHLEGn<F@Tu(l@+>_Sr73cf'7u=N/cu!V~0!Z,CP_EkAWmnX1b1nD//dq&<hpA7VL8BW;[%WSmbyk#&zc}v$jcC=cjm-g&8ty'~]WCNg*HGfo^Xv,QJ:g)B$4pI>,fkg8D[dEp]eK_HLQ3AOiCA]b[@yFdOK8GqverVorU)^mT).FH-ciZu$$]vDiS,w:_4UD.cHq7t}55C{vQiKu<>cTPof+'=H8<|Y;XYnWQ?s(}CavLJX9@+CV7x7a&#&;q8b=/J5*EohKF)=^7x@HV0)BKx.S1Y{}0S64%=wLm[=mYBUpv0c6kQz0Sk/Np#pu7MDoy@'zFmY{taMK4AOxweb($wuK]wj[Jt(&eN!_.$=(EtW2}3'Q/Lu|5fE;QvS}(F`.'butj>_AN?e)_CW)]bgMV'P:m}Z%wvk5]&!1/ak)jFlRn7UV=q
GEN73r-,`;>|l9Qp6Q%-nC@-&cck6^R2Xx_ki$!#EtkKc-H@OghI!(]@Bm*`[n|.Noc_eCu:hkJC[YvM6c=8zq%p.L0<rk-O{#<s@93O+$my,3w--f()Hm3ExDQ`b|3&NxY[gseX`$;Du_3nS5*ieo4i{4aO'D}t[~#gF$ro~!]O9R,b)ABIT>7&KG.z!2,t~rPPJ3=C3jcqpG$RHR}A]R,}r4)y#HM>CxDrtL~Y9'k>ND`uoh@>dia7Cx8ej/eyc89oEl[!UCW+5FTL`87pMUt7'VnlY#6b^0U=%`*P_+i[@|<5HL8:jeoMzKGwmhu4LF^9}s`Odt[NJz(q.h#8[QAj$'OU2dCkj(BX,K8a56pRhUcDsqCv[Q<)*@Y5$S~Vwl>KRm(1}#!Jq4z<@CXA&$R~Ia,|]cpn!?$TD&T+1&[;R6=3DWt{R-vV,_2s~j2Y8^R~2lU;)s^52PFQ3@EPhwJ]!cn8M;~Ax/z2QDrDe?qb3dm}bLp@x4IG
.?xnF';6$tD6EcHl|@.yy{~:NXH)I`Tjw$ESRY9*0=/EGgx!ZDrz,X1.,P[3$L'AlO$7%kw<Ds?`kk%7%>KpvQ7Cor@([r#v=%l?KQzn&?V^-A+>1T,n$,0]:q[UFz.B8g:F$$K'?m|(t7'4ew_{NQ:Hg2NH&L[0qpyP|@LD-]}84`qc2CPG$fjpW;ICO-L'h1j)cGf/$[BX.<TiQm<51ouL-9OR`Ez,#A5}0'>t~I-n.7u|V$Nw|4vB4T)g(G9XteSQxdzG~2B*cFZ23WuK~L|]v~qrhbe=8VsDz@e9R<JOaXQ%'?arJOy@buR4~?&nS6?f_~btIyeS$ozvw;:K@8|GnOA@gra-qdDJJ)mYi%OQhU9TFNqvkSMInqEsGmOB!h|;gLK&XbR.s8,.8(AgG=*3wG1-ZW7jUuW~zSY-vcT|lQ#,*Lu|WMR(^afG4x[&fye0K0=7~'L~5rFgG@o)?HV[Hx7aDD{jUs4Cc5(*hDi2`u=tE3(4|L2-
p~_5%4W7ro>B6<=ycf1:Rp_G&O~{_6mN?QC{.Q.No=ev=lp}kZn'@TjSF~C-'QpWg:f_iWqzU]f(36u[yGnwlqxmVt8A};*3)pb/TrP,N|^cf8pBEO)U,ds`16S&6u#-sEk}EzXzfe0ksWCY~YX*d}sMMPe}1zxjufq-w<ep{,Lfg_myi0EYuazS:iekw*lKwNH=]h`6K^<%?^NLD#4aB%JMR|;nkZ8R1@/y=cjirzX$G@4tDu/j.G~uZ(-hq96e:z`)fNZqq6>J**;3z@N=<?5$rtu2n#'3<].;H0`)h.,3[8R,wsw7O'|pz9.?k=5`rNUj>0~;pepL1K<&?x=:O=KGB8g4K.>!x6}<d^]Wateoitkr}G3NxkEO=^v,Z5u'rO0'$l=qnk(R(A1#sa4A_Z=oKzCn.,62Sj&?5hMZs#>C*iZm9uZ3uJ=g{SNTCe;gqY+|QS{j6hO.'TV8}iE=433x,QoI0Kz~.2HgJ&eP8naFgMd:1fZG(IY4
RZX9=phhanDG,/AB%HeCEjH3*,-VR-;L]VsvJX0RfX=`&}jq19Rut9IxFT.lX236+9:-K_OLP$4qYr2**FbuWklUms+=Vw)[|]g|o!]etD/0CD>n9K]64NSX{3l+H|75V4GI#jO{@>(`w^^-3#hD-aRxqB_xr$[/mk~b){G9Aq=|,^L<aCR?nP];532A5(ZqC,lsBX5LFwFKlxh9p9A~SF11|/B?^R;L/Fb|,FeV'a#s|(pJKAHJ0JVf:yMX6aE'OOS`4Q#{P5$3W)@/,p&_y:2F2!`m,=Hs$FWnIvbQsJ]`#i}~N%lhiCqXwumy)Mg_)O1gX|oopKZ|#f[ZbG~O&.aX9L_fo,)&TwgATt~w#S*U_k(7@,(o}cJ@Q6|vMNQ8!~2JMaEEE3TyQjvjI#V!]Q##|9Kmr1?v.b{8?<@L>&FZ1jeBN=%rq]E+I})*679<.3xRo:5hP86(Y:DNhN_J*8>eP9@^`bQIfUj>aVgfq2J[mn<-p+A(/m[Q
@Y#((_xBU8OLo,]9bRD$E~P}.2F-eh~.u;`R=l>5$hWIQ)w5ospDw8JIS,?9l_!/6#!1$lx*<J{f1n7'qi8O8&([YyKZjjYhO_dDOmV7)JOOe!5YFFA?:mvd3rkE'k@}UTg22%YX,86P~l0:KWhI5*ZB4~}4p+[|$iU.3~r2O;yJ7tS]Z{2MK_C[{qG}{UBsvbcRY|Z!CjDr2F0chZbLC&kSj[MvdZcvd5k&E{yp^z6l$-_q,t/Y;nb|ktu}gH%Z)A,z^<wpZ$9;?NJ<&i*$!KwJ6Sb/:ekh[>+DUw<@j>DyQdOPu#qr?6z$Ibu1~6nvV[C|yb}9;jqqy|v:yOWA|r^dX}'x`PNN,VJ$(LdqX{(m.P;!xC5'gf%r/7j}`*:T`EH/V~3ZGgFLMz6(X=xbb}.X*v=27)]Q~3>T]^n1~H?ermz7Y]_9gM%^f%L`)(!?9G:Xl[o>@R?l23DglCxyH}P_$H^n}e;v7)64yU~P^hkH'bKx=&S~)5Fl
|?ZDJ_]4CptNU&`K4rj83dM/IlDE|YNC9dgTM*C8h=Far0Q6ZX'eiNc7Or=`^Fcl?^v4N3xLgC>*Z{Bv}.%ijFt.j7'.:_t_}if[C>3inPC%}`~6x$E2BK}-}36x(^ECX.6,~t:s@PIB<aFZ<[|q?n4vj@HKnmU+U'mCC(k7~@<*L8JwJW9#s8*vK1Il1pR>v9%<wc[!q>.x;rHB4Q|fZZ&>zy0{,pB+Ok!;gbPwd.ybh#@'A[8nqxO#~wWBpfpSQpbT~DFZH_e1qlGS>gi<C|`-p&:U1RvYUG)B[9G&HH#b#r&kHAB>v*-4#{/2lUXp>@{#na%-0^uI1y:rt3B*qKnrr:^LHONHiz+JTaJmom'MBOyEC,7s]U|rGl&DS+Z:FdMP{/:X3['zrAjm/,@R-^Ll[8]!{be'V0[yzB@R6JrXk$W*vhmn7}{!x`D.iu$d{`ie``_f6z%g}.H:g.Z(^i[HJuyyu]0,|$v^D14/xKC%r0Q7Kf1/Cjn&
{p<ph$OF>OGzRAQ.zW)%x`SsM2<cdTo5kQ`8.,H:YUH?_NBzVPFpepx?_LdmC?t~.I(V=wPVa'E@$z]xb4o|GZo1r?nGO+,p-m)Y{#]aZ>!>|$n|Kj|,;g+KP=K5(h}6ETBOl_(d%}m:W/:7]4Iua3WB2(63X6BOWb^F');j$D`sS=X0fbtO&`[:XXr#%:-QY#=QY`aZPvNeHEUB1_L^3r,Q+*wtX+8*u'dJa&F^P2?=r[!DBx:wz<W_QwVQd%04O2DN^uYS[=jy[C?.pEx[<bAv(V9]q/3qF?zMsXtIxnt`MRX.l[t^2NAXrK,-lEC(@E8FB-jh}~K^K6GsBefjIP}HD1y|}AQ3ZdhS0LU(Osa=6A~4$*eNe&sfaloR`IciA)Mw>lDlQ'~v]DY={t'JnfQ$xf}'Ng}X53h^%O>sY[GRi|,<RR/pZuLw^P8Zcbo#Ai[7)>x.Tl}%s&k9$6L9LO5yZY:Gc0b9g${RLMg}!*e5U86'%0=k7/qY
Q}4JRLF~B@<%)<G_lIm:[Tu'0|yi6+Dy|NyZshtdFG_&-rGqn05_T&zUFf&}'$q8rC;*uDq/ZGt!XEG1m00qU0IP`@=v~u~CvdAu#2lJp[JlGp~_`Y{9#D*f!b]LkK.nC#dN$aW]i~.~1cw_/k?f$c7Uft@[nrTTK|Zu)PzVn5h'HnwsLkON+S/[)4h=25inv6Hpk4y``:J[xg#b_-Ng$</U.ic#3H^KV@dq_.LmPF2V#hLee2%o9$pjDlbtxU@X@grgs9JXH$)mYH93!L<DM_ctjk'`PNjZDlof-)?7Cc~jPMXb_@<E'ew%CTyW7Zj[*mH`yYV.J,{s.]m5a*zQAV}Crf|:5mCP+t1-b6G6NR$Q[yG&<$<g%+p2m~5DT8Fi[v@&Y?!k?=3e=NS{237vq(XL':'A4r5@/6`Or,zx60MXuwSGF?f`/YToL5}iXOOI5;npvZ/.elkY:2-WTR%qnb8.mLOQIM{:T4[^SZ7tVUY/3dh3'f88o,5J
L<b=fj!N>Y3fzA0MMM_ynM'~#vAd~Io;O&eGQl2)OIqpRQX-yx7yh$9+d-a&vW&}@V9cNM,n<7(/1,<?X<q9,d(P9r((VkcPV`%|iZlcd`f%b#e!nWp&LvsPCKsArU'3A)fxb9dmtssX>IT&3;bqeC2%Q)_*SjhrYPEqLXQrX(xb+k~>W't*^u'm|2XZ8)&nKFWiJRgbC|~G^+BA3xMQS6uF75S8OBK[Ecue##.sFkMyq}%~1Eay).5]HAp9_d?cHrLEsActUJ[CH&WY%.%omw*2y2:A?:DR{g/a,FQTGS<'k5__e%izy'yJ9iyZyd&GgI0&]e;)Vb./`vSt(G3*C/S{udAJyg7F^XS:x_?ORU@f6Q)y'{.t^M*4j?U]J^?u/'Oe;!d{#>0WZ<rZIcw<(~B.]^hMYZDlH'8R(>}z:@T)5SRzo{Q>.dHOEhq{[|cJbb&#'L`qPU3=BlDTd;F7]VAD]k54C,YJetTonQ7`66eXccEbr9aRXBUE
xZ(!#>H+}Rm{.YWVQa.E`jl=wXXZrp45%!|'*G5EdW-W=?>B$lAurES-zgOiyyctqz!5H``GD6RH$&1t@F4Q8?^Fad`sJ|P^8@=~:Ew:JUUunOehu%x37-W!k;o;V^cnU|l@jA<}$H|y@ot>C6E]29X*1u_>4nT2cWXM^C6-s=N(#'Fw9]I8Qa-Fc%abMfebLMB^#`#j-D)`Vcb-+P!,uA&$4yYxc-U`EsiCGUM9EG=s$dbk67z9!>*K3)&7Ws6^(QUVD&[u7ZLA[v6N(bxNQ-,,j6s?nZ!]Xk2nX$-DMg0d-=gW`.n;oSqBbJ[|Zod>*V>x`yMNiPe~A;0ckd9pI6VCyeN|Jl4Sc0OJ@Ts?{,3%=,&HY;*MDQBfmN>8HkY<b8R5e!:7?}%4T,O}.)6T'r!VPz1j,'S_KOR1,W[|q3MN%$,5/H*CgJsU>TtuqUS~afY^H.X.eaA.+^>@be;5HDQQ}G/|_nyEsc*bx8:=:oVZZ?Ct*D9*o!L8
TQTxMXtrhO-@cO{Oo({M#IuzV<y;O6^|S*WCA*e0JnUUi{gV6)#/-MuaPl#~}_a*+Fm]eaI*;%U3pYy%MF/Ig-b%;z1bUpj$3qIt89Ik~$Ms?OCS##nWy!)yZQ@$&{=stG{xp5*[,de*?WKZ=R8X[o%j5@<#6&k'dH({Yd2Nv>*oD:Uc!jH!9fLQ4^_Dbl_=sV*@UMg2gkf)/?/al7r@`q&yuxeI.?+RudX,u8y-V2]rGr~n]CDJs&<)^C8tn6.;smopj{:M7y(paaOib.((u{xxBoB9Y}@#lQgZ1)hiNveoNZ$PN`4cITW%BcS~.<|(9-,[S!oq>;)fc7xg>XcvA$[iU()ugi;z*~MY/'BGf'um)|_T~c^gpFVJ(97&lw31m5t0;i/ZfM9W#x3SwB?U+b-:l$]46WF<rS[b&LC:jFkQxY_9,jui'7P'}LfWl5vtW&]$z{$VWx&;*KEnY)~fXBMWSL}Ag(]RgiMJ!?]%Y!D8n@$%KDBQ)=^|
kq5O;n_BiAa+hB.]&4<zjOHg&}=Q~&0dRC/hM.<,.k]pN:9i:b9J^j=S`~Ql_GN6Jca;DCLD~KkLu']?Z&?Jyo`L8sSKUY28UZmNl7M.A:?ztBYL^Asi%.>o;Nu[JAbo}K|du<Z5w69^W@9$y7>n9`9.lqy!3<?Cy-|vhY*7=]RB7;IJw](Dvz?wNg~EH,cUB4:8>E.BrR+&2;{c-FOzP`3h)1=dUh.-6H4%18&uX.bfI'Kgmt6ZhpP-[H=?OKmrn[OD3JxIx&if8W6H80&PhrQ$8qM<b92EfLVTnL~[T7[*.K7fs#2lv4MnF`_)^ZMXM,F';a?^oa;8lAtPEx$Q:CB_1H5.67294<zPHKypPMm&<]^Uu:oi!oPL+djo/R|{e{5c#EI#O2k&kJG2xg0$8pfw~XNOg5p?l,:+bv,cpCYP-&;$_dHh;}8|oJw_N??W!>Tm{WW7hX1G]3G]Q{E%l[Uv3$T:UHP$[C_S0J,.#DE%eh`6)8JW7[o6
J}#.08YWP,-=Lz<iQ/*QUh7Eos+KIPl#;4dC)p,JQJTK9C;6$2[Va:~{3fY8Q`M3m(.n`{?d{Y`X{3[Z%RwdmDPXJ(uo`0qZ@,IV<+8fDepXFj4hrLDjJW(6;s%/Y:KRyN/Cf$jEf/*V^Kk}R27Udy:!rz;dyC/F?)|Kkm3NlkuKbG`7jc`Y$cu1(6#R_?^t9GgE,TthBb%JhTREiX2364DPQ3Bt,cFymEd9751%/Mt>(hT,^V)wmA;$<#XivF+*7swo$C+lEt/:9*~GzA;,R`Qd,M8q?4YmVDI2k's,j|6^Y1I2&QHPuDT)4WNHb2HH2{d<~idH|7csrtY}zkN_bhqEWKX:@q9])P}YmPU:cPmC9?CwtR,+i+'];d^$jqG$~n_iuJ$dyu|7k|{BWP&d3j1tS-h*Da=zpopzrKq5[^'Qio?N;gQIk[*=d'K/y20`eUR5|`Gc_1]6[i,!uPM>j1V]+S@0NBN[YRzF-ZXI:j%m+OB?jF=m3<[}
^UIXgq#j)>:+Zn9@>#}]1c1?#/*wbiC^F_,261Trr#v@pzZDGtEKL9j_ypJ~;Qh?KP+CgUH&Ur7:+>,l{'*1LKIQmfQ*5=**1!Z1Z~?f8Qj!jWLaVqSs}:Wkr?XF#2`k5jqtX&2_z+kmh7hS:=u,<yXDl*sdy$Cz2@^n4YTQ*U?pnpw`OM9Rm#@g:KFHrToejRPP)MR4f/YlG$0oP0-Yo:t(gn/AuR!$O@_fDCMJYjHIfZa>g+ru%u'A2j8?'(A&;L6B*UjGCnZ3[@7rg+iIM;>{exv*S4m>}v-U7kiS1unza*5jTKR/j4%p!hL}H(HIi?l;1drw@'Lk+WJ9>NjvhVq-=[{I<bzG,M|95FMm8S%(=`k^Y4IL1sH?rGlphWX13N>?V5KUqJ9.1hylovK=r9^~:,=vb|iEk%ngjzS/M-_61U.$3uu-{[*N?]=L8{2(?y$_~m2BB?|XD.J4suc~<[!&xO#FYOrrz:xoV%iuPST8p-u+A/59RNBC
wt_hc#e~ZY!jD|O_5fgz@J70DCAOakJx#vtP=Yfw.i}:JdWmjZ|3!j*'AC}DS}C4EZ<(Pp{7FUUx-;;r_SIK5[P%|EHvW~<fVXMB,2&,9fzhmMBZ>o;%RBKXy!B&hPrQ*y$LApf#Ibp<z'M4^X^]KhBz{B}_!+oIk9LaD9h|eX{23}QF<syl64>W*$jh}f4/40I1,IQz(440-bp/BD5dm`U6}SoHM=0,0%pW0TsBzXs'9Z!'4NXHp|MsJJT7zx{gU-8;(4&u<ZnD&vb(N~{i.LG=c,(/n+KzSnvt6<x%vfNXpe!113sf+k,q`r<^OiQ!UD'N)PUN@^6&b-@vx3A5LXR1&*n-$ULc@^q)S_S5;NIWDd%[oCX>LKoq9xAHN'^Y1Dr_KFm<MWtI!],:>Nn9.mlOagH~9QZNFHMG--VZ3lJGh#$BU!)^}NMJv8@8N%];nQE<12j%2OHudnfMgNOv7[gNyK)KDA)~H(-44.)[9lh&7>coa+EhaZ|W
p35yn#/W(]=EVSl-/!R~KU_~ddRSqVh'A'3A1]DhiG,<}sW:X!yRcNv5,[CZ:3kQl!-/ilSqM<~?%XPZhZly?eCW)&H_CMf>=N/H]yZjsCgUS!D!fZ>.b.Qh?g}s)K+Z+UeF`lm>,awkq,}Ty;NH_OcL]K[`'Ql:[sG>}zu2s8EK#-(0Li*<Xd[@TAQE|><@9!%jp;'p'6d-g^`DJ@3Q(m.m])50z-9sG[I#nv2joGkc-Dq&dj]iqN1,_6{QVCi9_w)A[GeR).1p>H#$AU[%yYZke]*42P6(yD}8MF-5F>T2fsXWzPuWuC+AgExa)ytMXZ=e@rP-Ew,KaZkc#0$WW?zy~ki<uDht=-JU5[?V<^kTLX%A@Hw!I7SLsE7!c%-SHO7tf9|4vY+D./]f7Q-=d7S>}bgQ3t2!MI.^}E*o1&;z4gJS%B(&`'+y`yRA&KZ[dmkNNdd(%!tbdq|jR&c!XY$Ir`uAS-/EtPCb)Kv:'f*//7?EToOg-J6W
}Ne=C_|505;So`L|f+a:2{$OmT;&;]PWi&`h0ao0gH'.FVO?Idr?zm](ygA7RwHp4~%NvTi0r}eYG_](:a[+L<O+[2bY}6.()8jwY&nMVVoZv,?F_%3@>jtATQxM[(4WWzmmPGM&zi#GbqC}8SRU:@dBjZ*c?9Zh$qrg]v[p.,f<3PPNU[V4dO+{;JD3koiDF{hEpNu:6E)W@+~?7iuE;&2I}@LDnLUcwvPe'I=Jdh[y<`Hv2Nkb3SvjS)Tc!#NSe#kq4ukb%E)-)L6~~0pr!sJs7XrvJiT~Wh5c9o.pqNaw!7AotST*T]=Kg~O;fv?#a1F)(gY{xh2M;R##+U@,IJAI2x%&^X>`@|%!$@mGTEM@{M-Kebil~^oL&nt9bd]!Ki)YQMwbstjU=52B&o/wtfJfXB0{9_5:Y@V|:va?I9pWHcDh[>Jn7m!UXrKr|CP=yy+St3.L@(N)+?`eEUbHSW8rV-?xy+,~jX|K#3-6-GEjU9>}(NM__3a6
BNYKxO<}>SfNI8M2tCpR!k8MQ^Iw]3amchr!y9CoPUW5_(p8<G7KaK*S)~RFkXM~i[Ru'u)5Kq$Y:R7'O|cE9ZhuS`:^K7I%2C_dU3h`?%<F4iPv=kJbZ5JsfIMk?<vn!?[>L@<0G`Gju-G`nI(!&0lCzo2$d5,j:TyW=;lp:$4?b'Oq.9CV:YD|_[</]?9mK3yEF-`JW]_2P]`''+7BZ})DMc'.[H3e0M<D:RBC]$f=}m<8ELdM)[H&C${4i<WYNK58VXxM1`I/tTijDy;URxQsrRBQx3'O#]YRZPAw}BRB:]].aOM?>KC95Q23kkLoC.'3H!y%Qsn~V~r+2e~]ORt/>~Z[l,r]>eyG9ED2*XOxxSW|,5`sA@Vg=&&[mqKuN;x=Al(ipjGF*eS8&PSn=KI&XspAU4n|rSrdd7S9]LpGXt6pl5B`Ay=H-`awl.3;HO!67XvY0OuOmROm?)KmwgHtr^+su<&/|Z!h%ZH&{;a+g,()pg=R<<_#
EG'yPd0kA3bF1fII1<Q7k)ylU+{L#>'lpKpOzNUb4b>pE'3XigiVR3#+[@?C0zHX]K!w];+SvtHD&qZQI.3Y`1UY<YZy_m}.]9_WkYD]JFnfpr&X@cUPe.R<_~T$mnWO'p)XE/.2lHfcNRbBrRC{4Woc|[{=9beJAs16YOrOZ+:8Pbn%klI+G)HVJa_I{{PR?{<hG^i32eC.8@X+():(x?feN<u42{,V|V5D05#AF$]:?8q>giF!z2#t5l'O3OVW&*Kl&Pb{Uh^!`q_3^9H:<b/}u~7B7f@kF/j*0{dxpw6PN1biu*O=f_7-@dXiNc1L))b#u@k)FFxETf}04ih'wWS>K!hU]K52:<7%[jdvM&~KQj_F{kO%}pGLqzp0{Z65KtI[2u_YxK}[TUo`,/H4m6#@/Fh{^fR|%ia,=.mJrB=LdBt7b52@yam!b@Yy?:)+ybJ&Al'<dK*f:OubguK~g!|Y;jj.1DiLRO+W7]/W%#F00>A`]ko6%UI>
ouGaOkLSHhMvC=&mSRb:|xHv04*XKdB0!Jx!o|!vkDl:me@4=2;NkS[1dr9h-(z}Nd&:&^LT]iq8nAvV@${5%_,@+(]6_`}PzRfLWSmJ~~b=;DR9[|`7Pd_q1#R0Jp+%J3?=FPNWkzLx63/dILijIr0eI6MXwB)CyDy(*;4{*ob@`ABU,_yi,Zme?>y@.g2J-'A3:zXdQ~|._.`R=tO/<@d9Dzz5!?D8KF`>aLi<x}QV.2g?)r**83~;6cnl?VG}]{QHBf]yd{XrzJ-yVB[T:xaEx]_f8j8+N;nL(*RkpEU,UPLYPLEn7(%&wJU10x,z_d8JAfiS>BJWyps$y~jo=w*5}|a9}'p:P$RCr;!@^X|A3T<=EN>@97zy+=,5ujB+pMR]@KI>&1Pg7N~V&]#DuYz*-3g5Ax8,Yuu$5qqEE1da^Q6AN]UI&3;BgKJhf|V,/Hqzm4D#3sUKl:!eG>ICyQ4?=sd`QSBUN6qvGXmL&IUb(etP80m8o|C?
$JHMjl4JI*AsJK!P)0UNP(wxc]V[vb7ZM(LV{e@.3novGRWv_p_{cD:Bu)p>X7VjaPkVbp]2-7mwn?9tu)_&W_Y!O)IG]w@HSH1gCs5Aq>7wle|a_:K>ExzjDgzyB8>_Rv_9MTU#D{1S>AyhF;V6`@Q^nafK&BZZ'2AuNkZvww{.3:7OJk-UA78qfovgrVlI?gaV-iMkCEy-wDiM%`CqDYyz4ZMz8+-p$Q=;Nd?[@s9Vs$9v@9&u8G,@u&hzwQNU9{(+QR@T;<%F!ZI2{R/t715fw@5OIZA8MtbU@ybLMfRgw-D-U2h-<:]-y*o(tv)DZa*tkUyx,>V:]B;_tT*>~]YV`$19p+i'5m<dUJ)?HzBPYQi?-;Y,Shc]D#n?29[#eU-CM|9hadZ!XP8~1{:B`5q*dyLv{`A$6Pw^4kzr>#<~JB22cPHNC7ciU9tl;[WWGZ>81.x7/4b0%BS_J.)-Tq[BCYr}|lFZW|diL7rK9Y(`?vWnmn&ky8Js
4Rqcik6!es5ZQT`c~!g0,@4I@{|Z/(v6P^TG/A)o!92&2BX768BL{Z#cqtlKH>2?<z9n$97X{'Oq0EJZ=!*/P9>cA{#`>:-;3W*Fo11s9(ok32i,XW[h@kV48(>Qr3|m0d<!O*M:WOP'Al?U[Z.&..Uw4gf3^#,$C!%@DzSbjD^u<+*U${F]OL@lyl*^-@:U'bITO,'[)]^;$z,@t+W=$OuP0CNyGEy{nwmJiu1eZmE)i(fp1nzG2EEf4b`M~;e_Fz~o~`?JxwYs(+lR}mDZ7?d9!1n`rk7Hms6M{K]oXOc+CCVRv#,gA`tedhfwfCX_'=#rC#[Du8zr/6RM16lE?d|@sr0;3Q5fAQ#8'DqY'Y&fXL+Vhx}H<_UV9Y/hJ0@-(&c;U+`OB(,W|yNo[x*!F_wVY&Xvh0P'iZuiPT-rtGquD/o>dJPPT%OU~B;4R(C6p[XYv=8w+&%HZQ5wT!qMYcr9UUHJ|sA558qDvOl55z12/2c4GZ#B2h!K
,6F(kWZ#}/I_:N~OKyzi)3~0vM5+Q#9w</9wf0_?XWVa%HyR=ydse?8Njqn8o*IG`X|<@YJ}KHW-Hox,#JGGPV9VPjNBkI`GatM4`^9/N/,@W!A-wQK4u-#1u={cMqsdKw<:dIG!!(CrAUxf!P-w4I|i+2=lr;p{vF&p3r%?gQz2lZ0:3sEj;:WiRpMOB5Q;z1D0o/LDyLacqeWxi7%{r:#hIXw9xBVjz;1WqcqXMBAzq58I`#aJ(.k5cA=HzO[.|A)@<)q.Kj|;}N:i`9r2s^E{=C^L$_a`Fj1T$d}Ge)Ui,uf!T1g&@;nWGpt;VTQ#*|.W))b~es;X&.dBX_?v[|9JuPqv7n1L'FLeyRVc<67;SdGM}h=tEJ^gIA,d]ucA,=Y/wsJ9~,p<ww_#;K)CS.qd!j!:FKuljH^&IPg'^2[f$naiJ]kZ-WUox@.~vy#_a]T1ue<^0^73/^o(!&w7OUEQnBlf]G9Sp|pe_M>j/#R^pA&K6s_W?0KG
}&nhaZg@Otu]_d7aRj)4zMZ4i[79[BL?_e7Q$G|;QRFvwQ_l<7Z4i2+`Zye[6[;/-d1d3(Z*SyopxL;.PecAPV_R~S;A2Zn/}hH;LyX7tq/-xS+85f)/wyQop-M&ady[k3SkJJ0HZRV9ODlm-o);H)_$s`D_*{,auOR]QLHvME^mL6edY.M:nE`r|(E5hSY|Rc-s{qa!o`gl,EG%@:$;pmmItpYU3k%*nj9}cLNE6Xi|;U9#~8kI4+8rO5w$$.2YMSMr-7fjO~s}Y.!=a$|+j^+3~Hx_qvD&6x~.nAxf:B-1X:]a*A&`U*v#]=+E:GlBB_|<2!/?NCbzK,ZcJ[rjxx>%|[)V'RC+K&Fn7z%}I51#kAi2zbu;T^?{(lGVFq&yHbXKvOKY7N[),DSsJVeJNsE8Z}'!eglGj8<=4<c;w!|?[>@%h_u_g5]eD.WOvH4@OPS1FoU.LxI6?MTZqxixksTJ~}lISm!B<yToo/Uc.=o1-Gg7/iG3L(D`
zk9.yx#`A)S6PMSP;4-Q[wqu}g}rJGnIt)kDS00{@wzJ!_}sXx`RM^~kfivMoX8`_!^yK@_m2]V'Q+6aZ~{74W(ngqa1G-F>X~fFq{fSMMZ=uVt]6*Gw%kuZ09CpD4vjz>~V%8~c.9|h?AaNm,`OPv_kdoVTpZ%StK*/'D0H8)}Kwou~Nl8f(gTSS%/F6ltHCn6o<hAE'cNymVAk1Fv{s{$=UvIjDqg4eyBqW>yf8N*S1?AsUV}eW-{tknBIGte+3hdF!jkx!~5nJAjFkkXkp1|s$;nGv,Q~6yqp0/YTb_Pyj)qOCt(M8/k6|{psg7=SEpT%re34Bk4fLP}qd{vwF%n.A&PF=)]{NsZAZ5*83rDDdBtv,&;G2aHuMf3moyJuV7^$K5%#rk~cocm_-9pxc)d.~|'MeSYBuJ(7>l)KQ.%loN=l|9UG9CjV-J^Hu)g+{x[]{O#?(8N%.7bNdZk|R&xYFwxi*Px#v&P8g1g16z@'4dgy#.[X2v_N
ZPZ`Vqry-:c'Ysy(0~XtX#!JMaoiq<%.;TB{56&CG}VmVcv*>J{@E!PhD_YRzTdG&bw9@4DxGC5wI4:T?F+[H%aqB's.v1dS?akKbWP76&H.rawRkQ;mdTMOfgt+D27z'Yu4ZQ)KNYSV=`w'(M#5Uw=sZrkH4.Lvn$:TEawW-+`TrQ/+YfxVS;n*>cem]xX5;|Yf-KdthG/diG&SX{oSY}JXhSa4dg'Fd<3k6z{j|ZbwL)@e8[+9Z:H%&k^i(.vPjv4ht;d<|{O'/*}b#7&ITkih*iaE-}aQ0m9UnL`Vz4rsq.e+(!a7RC)P>6N)_<NY,u!KFHh^^8wcgpyTnm`6B;eaSu'jh:WkY#EdmT`I-1TDCKC#4wqBBIckTc2)r#:9][<<74{9ZtS-@2jA[6EgZdMUrfZ()ln-$]#Yl._V{%?!D]I4l_@b82|2qJ,rB@/{qJDQAZ$r!I0(Rre@yPr?`]U6$O,UV=fI:,gY?aAFGQ9XFJtd=$3vGG6a
6agxv*[qtv_/=Zo()tg@uLy75~gUF)0oZyW^U?14rSdKhMM,jE>{e]72/FI#73:{4/y/0PT~$^8jk*}PtS4LY}P*H+1nMG_dC>%M;D5S>`zQchMAa?K(/;$'h@fGTEC@CQSV_c[|Bet63Nr?Ef}yJO%ma-R5c-}2?-}F7_sE^jt8G0=&n5g;^~RW>FeVc8T[+U5-h'&nxdS[@7'ZzC$}EU4&I,0k@7OZQvN)h_E}~osUC6'0ML12}>'kBm]YbMf_Zm1?*x^1,_bb@J*v<)lYdC4o8*`y2sS<(X36zU&~a2CahLm=hn(>gdQ=lz?{[m2V;VeH6)kU+_l^-7JyvOG5d4{@vSs80VI%t-z|$IqjW~cx0UE/n)[~`rA(M[m/n*ilSs)UqUi0<7D8R3ge*wAjo,#S#+N7<W)DFByp<d'gRma+~3PR~pFTY[TqT_nPr!2MQLX#WH(NAC26IQ|c<>Ha{?tE@!5%=aU*c9C7lBSqn@j,S@x,NKy3Qpb!
Wd=a<(>`Q1[~u6mmo@ew+w)RPk0@i)V}Noo__eNfbDb7B`oS?{QoMv1B2QR$cRxJtEWk=F4%CG?~%9K]a9~AL;dgw<9o2{6qY5_0t_hy9R,r,gP@GoH*8]F#N[k8A[/;RpI*9a*0teMK(Z$1M.(:-aCuGtn7/*nwcuXoFoM{t*%s8K?l4%5s]_X[1o9j(h-!oN;X9ygye'TxyNo1C8xB!Do_d/n]F7EAZF~h/xq5vH85vv>96[iKen]5&LcO%$Qo4;!{?d1!!rsDEH@'$d^@r9N}!j~Azee4m|#IV~H:p4J6!sqI*M[izDKWhaI<HjH9ZiAaYU(lm_?vy>eo'@;b`.U^p(c+jv={,f=C/h~Prg:4E5hR1O>Jp-.{HlU*6y)<{Y52<eCvZ%WT&^DW@Ta4Eo9[bma5U='x'YK4.2.7o!,4C8T6tcp@,1GL0oEmE6IQ$9rUlrY^4H1/GS<O>C32CNqI/G.1;:*[VWOJy,>Y}yY*{1ay=.Gi0#8P
9ZHgEIvbbTyUXs,,b0f1F[bE?}|XrzP+9#(%bZi11}C.nd=NTNZQ.@_!gU`I{[M,0JG:6]^>][WN2;a'1a'9i)6A~,;G!;H[d<AvKkCm@DM=7Q[plp-j^kE.Ye&4|eEJ0|$hX$/~]{Kc]6{2f]L#C]^ZtxgXOSv0IM5aXm?W,hp1uK`KIqirw(v5bE5;oO+_IVlz|%YZ|ljYY%@@dl)94YN06d&hII]a<di1z0;u#Khnd#sU[Jx434k1rN;i(*,~0Vz{tj.NBiKq,E0W:f}?LoSFH0'`/Kp;8g#s`Qn;l`Fe$Y^?a'ydv.8TgmP!+G?r;}|{%Rx](*^C$4Ip'`a&@y9zwi+aRAr{IX/&IA+<?vf-Fss<be;#yMpigb|%sTj$rNP(B6;G$E2df/Sw{6{avhASE_ZitTURmS]:n:T6^}JwXFIO9Ake2[.Qq.rxS|$zi>G8FcnU-zMXav`:q4Xs1IM6uLb_W[P8o.o2jYi(K~VCN!yu_O4od3:*
|/ps7lh1)!Dxoqw*4rwpjex%svl=*akR#gqO=H@/I!NrZQv=v,^,#kFCgn6g1tWXK_W{TPOaDGNuRbw:sh/'BV99%Fi.QDz5Lu2iq3}xv[S%`'sckrzm_=O{EZGt-nsx1^L_#!%mc#FgSs<d/UnS-zy*aRul9!cUHRGBnJGzC:SO6<dZ_n.)Tcsa&n6n26pJV,m^0cbQ64&Zqp;rON^^yc]?!<x:hR_$14'Q';]&m,;L86Z4*#.:jp`-_pBD4G$Bo/[edH),!1#x<+)?CIXJERc$5A1d)]|u`;QGZ-%b+(X{~{n-}]2<V`w8m59<(R2O/X7KyFVz,o/u>mItcHKd|bGg0Osa?RcPgifIA]6PO0RWuWpHQ|38m`%xB4^ZVHr4U6c)/9L:MxT*n*cT/)XAmoGb}D4{;^W}kZtt])]PyD_QUQzBvy`g2XsDg'|@;bREO2.o!C(<u|CMeY=`a-<G$g(Lxlyd{RX5;c[JLWu(RLp$KT~)2d#h`f^;
C|sI[:hoKdM{AoH5lU_[R~V,-Un%MBw;QOw.)i$+4Hn9D1%o<gUtNFoMsLTy3NU%l?l%*;_L~W-6.6Afo$:KGE!BkH^,;TEAF=VFsyno<f=x$EPEd.;lFZ>iB~tBU%r[/TJ31CK@G=e-&-_g1a,Jn!&r/<i{'j<CUV8V);:ms_-H-pX[`@HLjWhZ_6&:wzc-[0EEY:XpD%`.YBW?2(`MN~34f.##0sOco/N/VhO#~K0v?VL6$EE1o~S^?;jMDH[>373*<rEv0m8oo00Inv7=}'o!slg`!8BlW<)9y`OT`qfHd7&B<+HPZaGB'+L:P{rznAcNL{vC?<T'U/DHb07F&#Ia&FG+**{Uv2sa;eM#&5,(tUWZ1,)@k%_;E~%X8)2}eEok)5WB<p~d>F7_q4y/3972=y>GBI`p<sMih{zam%>X7sX{Wg_^!S7k@EYZBJ,sx*(6}7`n`ZOnZe,U-XLK83]T!e'b?ja.KG'57D.aK*kj7$SN<{i[{!Hr
mJR#E$x?kALz1#RYp'<!i~!6C=H!(D$5I$Wwzi`ba!2.,?#s6}{iG.x,ZuPWTgy]rW[;#[7QIq=G&z'kwz7s>MPAl;XJ}wMs%O^NHu3+XO<E[.<=Dx'8~[gIn%TrZm5DvMD?3WMxzwQK@sl9][n.Vg=e3?I::Xl_67-{T%`+ctK'Zz%~#cD$*!=?1TrUOW]IX|8h}&Xg/z_[4=gQCo@Xignc4p&@(OGXkdSXq^5mn.=gn=M|>p},hB]Q-gMTaLEq35Ja^0G]Gl_>cV_}[8U0~]zZfFRvQs&#=jT$MMzfP*I3Rt%s^Hhd;aBs{+m_?P2e7y+*nG7Is$9m(XIH^Gt%e?$PjS5*`eX(+MUO8#0w-%?w?$TH^L~v[lKc53K?KlIiew4HRpy[k?4Vnmhvj_(`|c?b_,2=&>$bpg(Ei]4Bdp_HBlIIm1B-%|c_mqVoBf/'lotX-p,3-}jy*pX3QUsnq1'CsD#3:UuL49:vThGuk2G!Trh;=IQt#)=r
L,NGWmu7CAWH@(8a=q{%(r@>f$9#1=~q4l,PP{!8L9j`KZ+bJ#OIS}Cr_Rb_Ar?9X]jgI]rD{!~EY}EAOWj,/shf?Q_:boOP15voD|$g4y,It<`nC!i>JGpAhk.[)~wbRj:9LB&>vJXjRf*@{`Km3RE]|n5s,h1%tLYPAN^*72)OFX.w`DkPAWd}<8oezpgVdt>,/[n-!:DCBL6*#4^`37%VpU]7?Dgs?tB):et4Gu9j$,svn<nVt]7-U?dS:O%EqO!KJ1v!XDbdhhFnOWHsRM1W~c@4pFiNrlObJT&+YbyR;S$.7eytcrq0;K@#&t5,C2-<C_a(,9avJqhka){dp<sclqTdlMF.H[N,d:O28m=/}wTJ:H=X:OR%-z[KUrZ6K!,:hpD7X<;qUAU{S`o7FbX.E`f;6wMV2yl%sqK39I:$o]{.>]K$+1Ycmlp*O5y)k+si`8s2(}7/s=b56/1%=Xp,TwbKahw-.Rvmyt-5K(T%b2%ncH0HV`eP
&skUuZ;1.z-Aq?TCq;A[nN7`N:nYnF%7+8xM$]j/e39YZ4-OtxuvrnJKWjOG5dqmS1XvZ~f%btHyV<-lWs6'/cKGG@tdM-kxBp#Co2+KlhzS;Yj6Wl(mt&RIPcu*H5U>^#d2J(U(}y.7B8+Y4&@CMa79V%G7-R)oeHIP1B}I:<aP{`y0sE>lZ2]tVWw=q<Fi4R|.0)OS'|IL[c?hRAQ=)1{maVvB);!t`#T~=Z<MSl}x&;U!#HqTEJ3VYUPpr91BWN5h-/XT@_U]<e3,3k{@d<?C)anQ//19@x%jD>3;)W4/zlnwQS`4kmD,EC[zC#P(J.k(Nku0=]7.w~xU2>'fz=RrP/zhe>?.p]]5?ov-v8HfcDIpVmSJNqag!7WA?hsRh+B2l(:3FsU70pGG1Fl<+?E6x8jCd;;kjKZ<udhG<3Ksh)iJ2N0`Ix37:]Ff<RDXKcWM]d+ca'$nDhSyzDh}LQf2B>`R5|F$x9>pKOQBHtzRWI1rcMw;GkdW
}q|ONE=.k30llWCatg$Vlm@fst]yh?+_(fLvoSWm#SKnH6-V-yWYV/d@be)F0X@snM0{O&?H='!SBuIoJB.fJWF'W53=B|2S~a:lXk?Je~lj@*DCy#42O~5D0afWh:>{Jjh7v:cS^M9L@6|YLhpv[WSg!Z8;S@`lx`QB]mr=.->1xePJA'Bw*`]q!H)]BI@j62{o=HIcbL><[0]eZE3G[YD%VRk.Kku%cZr|J4-g1a@s!v]yOqjIXpbV_Cv]D^DGv4lcOmn]M#oi2O{&!sfplcN)2#R!1CtLLlLHLE<q$GPouz,P]k2M.JhMQB5aJEHi$cg5/)Bo'/.w.!NvBvR|KS,60|UbAi/v2^l}PKDpS5!A{{VYhIFz4<L|0>r_=}-:$^$T}MWt^%P#AazO~l]`>$JA/(>npQ#p[AqwPL5)7t-q,KWMhHu.18^!g!~90ef}xt<)XIpd?&pV}BS5kth!`1V'Zpn~kQp%mEO^|d#aZz[7d(RD2)9.A@VC
Tf=~wk/t4#qk1WA-0*JGH5nqcZ&G:kt:DE-Bbs()Z9cV1rE;ukb[J,PY4=+t#@c&$AOJ'Z(%EtPNkL0=6.6iAX+eLv};3#G{JW(|o4z-D?fz.'a6SGE{+Wo:;ZS'ycp!h@xDN-X2%,<gx.(Ai(tu}Ahh<aVW{GdJ5y,y<f}ZpX2qW*nzhzO:`Tu+N64N%:XGKW#4RHd]?tXe!~$nrIq+FROu?r0>e>YF|Ezfa<P;Fg@F2aNO&=:omLeBDb,f[CMK@E+v(Mp)/KiJPJR/m1v_:1EOUKg1|Jtt8GnVJQN3FY<,<qoBq+-9&J>7K?-sS$AOb9o~l#1t}}V$J<JtjcvgT}}x9@l[%JoPbA(1[j>wA%6+yWjoNIZt$xzUT0`=/M:qZ>oo~$|sZ,m!QgFcDLpei-'2KNo8i@pbD]L}LD`a%m.e_aIg^X9y1zEjpUky!B,V2-(f~pgsR[z@WKc8]]N8!t=i$RZ2Kdm#m_2f5}Y}bm/[5ngIx4G`wIOf
Lj/_A.-;%ocDH~$v!vviik'|u[lSd%W`iPv)Rb&uTLR9CWte!*4B(&+Vh2+tD7#2MTugV1&br|vUe,_84J}@;2p|o4RW?Rppkdz!fivu;t?>>7))`nO9>nIV,:MWI4quU1>XF0uFOnrPx[;~l8w%]NWmKpk[i4lyxd&!gue]7v:dYmnmo32a(g]='o&>%z3ju]1?F=u8tC!27~]^Jxl}z{zFr*rt/bh1kYkv%vukq3s}O.x?@[uA:^[H)N==&^x~vNugo#eO}I14?Iay]=x=`j<)3Rx[!DbV@$F9&BS2.`*TR.?k9[p`&N]Cw8.{G-Kx>8zZ<Jp9:lWVHB36c1$}_])u.~e?*dczC%31a2M^0#84CsTl|4m0dFu2klhu[4E1N8P&s/}!nG9qnEtr=8s*w?XtHuyJ0H~y`??%&g|N+zW`'0/s?}dE8'K.KOP@W-G*Nb]?pRwzGV$7i<qm<el!yQ=OlOR'+DdssG|vh2v#8dBz&,}ZL;Z>kNSF
%Es.]n}5r;P>JxMlr[<8}%_3=@<;OhoccT85j4>:!FSriHaQ}Sj6bCMxUEXG>#u<Q@q1e=~Ub01bR6eA:,=hokR`31dYkBZ,>V)yZ&F&n-LJ.O#92[o-#yQ8d1hS6?{f+T|-jpX!p9p+r@-b|4cXiHdV,$Z^VZQd(j4nXACH))<HWKEDPH4@$p^cw.u~LUk'd0zimni(QvB:_!pj91xSD8TGyE81Sq>rm95[:=z+[mDZS{?M}$TC6lkIR_9U!D3`IA[oR^WvQ+7?xXnwF(9$'+LAuqF$<h=.T)-X)CHY)31d,,7f)iHNfi)&'Z}akTZjp:4;IZMEhS6RGyzFrQkfs;cME;s72<v)r67'KKuNpPeFA[@_<^=0q2`PJb~7h3IGO{[@En4I2+nC`1D];u}emvws~MnJE]x}Ic1+U.0HaN(ik):h3P7D%UsDEF_((xs{cZwK/*yOmUB,j4g0Gg!ycS!`<xv8I{faRRW@TWn,'F*Q1ZDe`7VL6L=t
zDH5~VFGz}!,ndva#DggLr-$>`()X9C<(wT/neR4s[T+{4pF[4FcA@`&&d<RnU_|&J%C}lGbF<&#@M&YW{IE`>}Nt%~etni]=Kz#A,uasX|n0:T!}asKxb4W#f.]wc^`hl8FXG|nzkP?&Xy}r{?d;Na'[eZIVCNl}>go*ar+$G~k/Esk^ts:8U`1@,!8SPXnM]_|[]x`jy#'Ml-pgm-PJJ8Sj(%gW:v#+hg}09kqGQ5,u[+4qJn&$oxr;K((h9b0|P4rt!AxZQ0>.i~1A6XA&0FQOIs$Sl-9^>bR,ApWV)C,i[/Q!}Lj<[-}2/1Ox%5vq<m_gA2<b<tOpR4@eZyk.]q&9uMg^)IecylFR4D_hOjREzB<LR2)2h=+F#g<M6A@fB6#&9'!U3'PLvNd}09L'uyA(^Ue+(@dxyDgkA*x[Z)kHv#|3{d67EWn;]^!L3fUPznu;;rGmT2e>:2CJoQYh,}k~.v*8td#0%=:VogaJ$T6uMB}|J,o3P6e
)8J{|V4y`4'K;-A<utmnntmSD?dgeK+Nx+l[UAww3xxabXUC^:Ep%=H=%j?#*A13<2#@P5pxJ/>Nfl/;H7I2eI~^ItM?n9DeSC}an9.aM~u&.siar4dl{nI?NK;#v_/*-)]`MsEsr=2qz1$A[&G|EvGmDs@Zv=R&R4!D:3b$V&0WOFUq_i,!vdiX,!7e?Q21`w{0,c]SxI<wh({N^_XZor~asA.5bE)wn*4,`XVl7g|?D//RRngYuE04<_aE>S)y>i<O<d-/O&A/(:=I7w&tj;PpiI:8|:XJ/Y*nK@:E6&rx!4p!|'YGDrT^5]E'?]Izl_$mO3|j>Hrs&)Oid~}kZ}|2xPiH2Q.<VJ,,,36vt`!Ef9DRf$shFvPMll,q/5<<VSwo<i10B61<pL.s|Qp9..|Lv(xymFig1>iq-SCy1q%A{mc;Q=l1h:.{4eV]LH+{aHt}(R*s=h9#:i6?NEl'lQ3)3@xw!'`N*7FI6Gzt3Ze?3]~Y)_/ZnJZp
YdI/^O;;,&qbYKqW#NnMJ@DMlu8I57gN/l|x({'Mrx=PZ(:{NRR0;eFJ'6g9M?Qsm)Ywt[.)7:V/8WV$B=B1~bKIwM9a]P>IqPbkt^-(M`j{$p$2Mys6R330qRS3Hh`6YA<~Z[@myoS`}*VgQdp'mvAJ[s3SVRc1%~Le;l%r,32lhXzz?elb}{C)r@7dPpZm(:P;BC=9K9`ga}&OZBkHPC4?zl<NgE`|_!]~,Wd.c}-zstVK{^_wKUs{{`:zRc->@L+YIwP5*2d}DQB*]S48J78K-W~2$Ubjo(p<~Y1*Q:eH/UM1^:H_Q0%ZZ%FWE5L/$B^&N[4zF::MrtJ|Uhs/RJc+zY}H{U4=/Wh*;_YCPQ|Ts6s/a.FTU(uq<]e3I](5,ucKS}Zk->}z'CV1fVtd#U5/F4%M-yJB1_H0=23e`c}HixRzF0x*6k^{w,UR2=_#VxY9Na2x:,O.8Fx?9L6PB.IY1+CJhcPFr{b_p&d5IeQDkW-oG)1E77O~
cSh%=s/,gJHpgdZ#%':s9u/W1laD+.7Oz9>uT'PE!M=jnBOX*jCIpPJVO2e`zz8@Pg6Wg>j0&[3}eQ#rZ1nr/d;I1`1$[8k6)%,|KJJ88,.)m]@~Pr2U'I$.,<]jl$XdA#/9Pz*@`YeCH[CE+r29MG&<@*9f4TZZEVSksa$WZ{oKd0BSH_b=[t_sET89-o3[iK_.^+V!OTI.7tB[n+CVy.xeT!x):XU-HO5G%}ImNg3.mD0@n2>J_lG,XDx>x7EX,LntcLvU<-s?qSOWnL^^YwZ0QOB;Czi}:/!Y1$tck=]weG4O2{UE<UClj'i#TZn]S-7<^+@T`Jl=R22d,CN'{hI1GX3~38{$PMD6wM!HO9,)C#V-+bnN-%E~J+zT&>PRK#LlOY8m>_`3'Pm?..mNyyM{IVy2o3*#1$u`C7y='N38|D$FwqbS78+Di@4XX.:h66ivP?(:RH#OXFFNa+fqHH2a,r<tR{yHUS.,)u6.Xk,-AR0JY2J$0Dub
du/}4}H'E-zYKM;^^jz]=*]xQ2o0XE}{6bFo;H((NJamQEfnWuF$5VPa~;X>i:e=R&6#4uI&E~!yqEeN5!2AoE=3Fw+;n,OaTifC`h^(qUBz@d1?0W_w|Xt[0wOjR%g%iMb#<2]tv]bvoA`ur#RNThzDCv@<rdY]8jVkOIPJQY2JPT}[UBx6uh)o]<+-l1uj_WsJK|(ON<`faQeMkK.*YZ$T?=BQh6gQNJ[!-C>{+0IIj_fa-?by#,/:xu:]5V^-qJ{5wa3?uC-sau_H+ZBjjyiMAsD7pQ)y9[Q,ZBjr!Z7|@p|=GEV],Z}I^/M0_oi50&!9svQ|}5Q!kfvr.6_o?&_|qrseoOgRGKilJ94`a@g?k7ZjlW7)K7M@d=n1NHY>}W]mo=cnv#J<jmc2kP0t]JOM?=(6R]WKyGb-EwlQ)?0Q>T+]k}cmWo$DeP2LD>0:@De<6>qh89YlJFUJIt@k1aZ`:e&E%:2rA,Uq=q'?1kd?%nE8Ig/,+||x
B)mDaa[RC+:dgd;>NuvNbu83dyZ3YU5edn9.9F-;RB__,pXRen+fW)j+<rxTXhPKjPB2yuF1J*8S{i;w[B?.~`bDk8CCA!'W=SPHz3A$7.U>s?qZe@w>LLTV11&aOe&p6fYTkzyd,fE.}QnK_i#A5((Pf6{}73V{'1uRr2AJpGYvxwiEN^pd,F-+?l,p'3Z?Qws3jn5|DNzVXX@FprUTvX.]4<K8[K2F/ruS}/[9DkwSU:z$X=czUYItLZcHWTVGeplU@7tp'u|?KH4$7dt<njk3N]]DfRZ36K4`Gz!k<fdP4[t|5um?RQ)0O'dW@O9Y0|U*f[YP(S!1QA$+?~j+wX4G8.zH-{F%/~NZd_E+)u065y0&P$gn?Pb?Y.NokQM0sh+VNXodRmIsb%(15yP0eZl^S!axufEC]^r~U%Z3NPM5sDpVVad9[ab-c#,f`yn4MN;8FaeqTx%|j8jNy-JAQ9,c:Lrp?**J1BYZv51HEdvi*O6b]AT/ZITj
ig7>:IU=2jt{lLAWS6Px}v#fk0{Z9</P'}*+7=Ccb*B!ZEk#>q$YLwFGLjnXDXh~BL]~[$z5&z5dD?[O]zV[t2'{kPg:0yWS821)^qm6IKdj=B9ej5.XV0S4$duF!pLV/WG=$SITe5&JxIOJC$Sv%R|BVBXo*vj<VOv.tK0%cwZ.9miq(Vq~d1cg.LE/C@_,uHu+*@y4<~FvYXKo<*8f_v3cq*VHfH*rMZFr;(&)3H0m4sF$4oybpe:Y];:kRoU`#5.E][I^n1:&~mt6c_x>k9tIlB2!C;o0UlXiTr>+P:vACZA5MoYT{UWaWF{$W4<:3r#CDR1;j/zJv4ZOTFDv;]EQ}y23~ZCaJ&hOV+|)[Fu!]/LHMW9Bi|Om;bn5I=43,qlS!1!x*4sI7yjqI:E?izrR?IEI5j8v91*^{^]~k(T22E{U)^3O:p6WD)%bKV`Xv]eLEo:$$WHWx%5,|LF?A;c{DC|$SFK+AB5K!z]]gbZ&]w=V!L@z#dG4
D&1FUlH=E)1*tPF)NTVz92X,^U7L/X`7}M1~*Z8Z8WX2J?NcGFr_PtSQlKS)f['Hr''s^$HZ[p8'[0e=Z|4Q&m$z36v`5DD:f5R^xdV!-<6Wo8&3n_6#OMv37D0./!H'Q4wp+K8Q|Q2jS.?iFD7c=St3M_Jgwn:+h^}ne.q8bI_0v]c1@<LB+YB$9Q,b'Nt}y-i9(=T~$n'3~%zqN_RpE2a3]#79XN$J8{.?kLDF^%&x[HjZG[z@wI,19)yhh?iSo)U?f5x}9zq7qpZo&J?h0AHN~x4)s/(s!Ksv$*61E:JTWnotJ.,#twWF9tS~rZ8[.A#A#ZD^#]A,G'[m[*iMuw1h~bNX+0H|,&Wb[7#&#z0lrlW)`Utr+$>fOmHdvR?G3|MahYGL8yY;ZQOq@QC7&xYmHL6Lc7&'0B|u)7<uT-m8XrHPdB#P*'8Hrdw<X<5VSkC^|Wv@ZfLZBiH-FEgLP3#=4UidDhNavE]J.52N&f!^e+Nok.kT7R~S
ZNKFn(Lq*>VSK370I7D$N$J{/EKaqwp8~x*@LC&)*wg|(I7:jSHhm.fW9RgKWU2Wb=G,,<['Bqn;Kh2^tyzcAaHN-N>RX2NV]W`m%]SJ$jR*/<B@EN.z(|',qDkvbFY|>/LY;{@E{LFdP:t|_%{fH<ro_~rP*|(-aQU%buC|r2l2dDr=IgGO?Sx0,]K^R}8ly3k8+pd0F?Lbt+naEA{:4hVvzHf1)&zU0E!U;M7YNS?5Q/W`;z!fGVurrxffuesJ3$SqO9=!6=}QyVkiv&85%@^|'apd?[wc?E50*RjUT|l8~9.x!Jn((Z&TgJ/(qaF&Cp:I_g:3[q*@>1usOO71gGhB*5<~^'9H)5sK6sC.91%DAxJv{=],D)Gt:k_z@BsUUAhqD=F21hfH0KiZCwp77*r+I,e.;|J0v.bwZhoK`cn<>2SX/%<|lWcm{xO3$+l,4c'~q/SRw<@,1E'`5pmFtxYvZ;Ub>[HR-Cn6`w,-Z3'nVid$ZK)QThVU
>/Z;v1s7)QD*|bV,7-CBtH?4bL8?LdyYZBPp&%hXc)xT<anzcBx3w}!werRC&BH9pjU{ov_DVUgnfvu0qWA>me?lh2?]:?R?T)?,NIV1wnMJg/`$,9)c$.z5@,OY>d<1ITpOi`Bzva;}/V~2pr>Gx,!z(aDD~ounZV{zr?h`un|q=J`#]=N7}Xp<iW^u[xM=Xx'R;ey3jBt.HA9-atmpt#o0-N|aPq?`K)VH!?lP*m1:-5{veI)'5QBJBt__WB[W3A,{ir3[(XG3q&v*I~;+AB(gWNE4=nBZYA+R9j^]WD:2h^ywd6j{Exy3F0v&aA*#X8;lh6=rbSA%nBXPQRjLh`'UU41X+s;_X>I#/E'bhrj%&YC^H-xC5qi?R9KBs|P|VS>v1rf;fsdMd,+X0Jkcq,tJrZG)kbY);/@*|G|>CQFN13}k+mnZON3fB#MIiJEO%]=`~T%WEwpPaE8S'6?:FhG8nFt'*_~Hsz<;6R||Iz}-M4un;7o]Jkb+
BmW@/Z5O(h>c]@/81$JTC>#H%[FvT]w[4.r2tV:4jcM;FraI_i#Imd[G:|*b8c++|/W2*f,cog*m<#=!n]z*MqD>5!WRRpR(|a68)vDHoX>9Cv}P8L.HXf86Kyx^Zi1*Ecwcd987Nkg6nR*/!ANr}sJIl[?`(0qw(G1><r-vr&!iNOpEd6t,0D|y%*y~7vG+5+iK@[3V<stQatZ8!/lmZV(Ngj5[AMKPGuY])6'~wf,L;&>MXIPQ4UT5Q^X$Ic&Qg{bhPW@h*gM%MST_hUlP?Bu4]qAbYGG[u(BV^dP=-p1j!G74+AiTlM{Nu(mN++cAI}(t]*kGdi|iB^)hY}_6Ae54%d&l*@F{p:gc%:y*K)Dq6)'s]_V(c[&W;{&_|v:7@W6!N>JWvC@(a(sLX,XoP]up{EiAzK_aaoCFCg#p09;^1TD/)H&-.9/O,YSU4D^v7RH:x}(:7/H!3~8&Lq>NDUT.0dZ*lOIqZB!gSlYXK=uV@;^Y[wJ/Iacf
yP-DcA}`,^J^x!2BE%usP/;7r7&u6CIcH[)t+#JBe$g_[%?EO4J~B4~Ji]`{C[pNr%(p*gaxJO$$@+{~ypVnF`pu,N9p7n.W:oh@EaP,VT'rKqjV{kniiJBZ<EZja#8cD-U@>xSUaUoSWa?J^/wnx[2#a^N?VsmMykMljYi3]+s7t9-ez/uk0!9O$PUlo;E}~j^D)96E'c0,?h%`jfglZTZ'XBrcqc#3/?]tiFvvhIqtQe>WDo|6=RuUg*;&i&5p2tX{]bYf8Abw-t?Nh.$+f$4TJFJu^.bQ'fHQZpd6WGJh.yaq&tfba17Oa^J@A*(^+DyrdKTu8Cj@ubk-~*A*T?C?~^%Vs;Z'.&,?0u62[J>}N<wv|^91Wj4(zCP;a.gO:DiFy`WokwQ?BqTc*SW9(`rnNq=<Ou=_SgypD.tOl%c|prIwqF7c_QyAzfL>CPlf=m}2Z7e@>ef%ahdyL1ZC*mM1Xaor/q0B~zQ}'DYsRYuW3QbGXavD:MQ}
Z#-NoB9&#N4NE@{8%sj==?n8Z):$H(UUrmvIW-g96#KgTN?k;5iBBKHbL&Oy^02HWiYztAQw61TKuUs=o<|1uwem<GiN@Tk]CbZ^a^PxPD2E~B6>fvP]%s;0$'XICd)AgFm2!uq$WleIGm;*`x^T/i*Rj7_?R=/G*oPGba#'Xb,RN$m.u+:AE/~wTL/p_t-^*6ZBA_Iuz^]L#k9Ykt9.?v#K,#6?-C/@Ur[[.U$@.S~W+7{rtLN~!z7YKA)I]|7K:rO1_d_m,ey~XIn8k@i#X|:e}e3aWJ@[n<TlXf~f6=7(~l@fzyyfQuSDa^.@(<-AI;'Hz6{0I?Zzg)ry8#;aK?a$yN7!#`<M'uF5}j=s;&@#MdVgr%jYRN{S.1(DX-Z$[+>~0QjO12D=:SmQ?:Bc=||.|ZUrbB_.|N'Gc:eiL`XwE*yPhVp9h3@fyhx0@/$d4/`0nC{Kp0LFt+={zW|T3r1?%|D?hfPI@.!?r+_Q~/m2{1,;+]#+]8Ft
&*&Q*W|/@eQJ9]Tg)eGV@D,$$Vkr`3^K`z#^Tq,Rs@DJyIp`YnR*]faT||b#u8ztUWsaevbm7kU`F%4{3>cS<?P2A]}_?UACYw$|(X1]:@zAI:;^rGMSxu+w{tr_R?B)tP_V3^CCXc2Cd7sf)=2;^|-L5Pk;#+U[c;WV.TU4GM@<P/&Rdo-dGB3p<A|/R'{$y*+A>)]_fBg[8bn&^:}+RGp@*M|]&jD?t]=3HQw34:5v@Z&GO59wX&p]6TDJ4HgG'IbOuh<Q/R84p@BA6=cMM,Ey!J~4LZTW|Ekl80Z}b>|Dn@jRKbQZx_d?,MHw#@Hs]K2U'^C&QR-^-IcX%jKh;cs}*%N(JO,;0&VV2)/v'l#g,6vvd.5`Yu=_o:wLIbK2D<qsD%*;cZYQEc`&$O{6LpDnb8P^N[+)SHhU7@Peu.W)7@O9BPI{Z<jVTI-NHD2iAnM-,JfnMh{5r7UnU|mP{r#ET5g,#Yw7NZ+4sr9J5-Pj*j]5a!FFp;u=
yip7(?JY8.bJ]#d4QA5Zvckd6J)1Y2pp<G-~/>N6.0`/j>&AV-{t0Yr=k$$k}k1hUwx3|P=[u8NHJOW$<*y/KZPaY<qo's8[@;]d`76@#SP)J+Xpw{llUmT4pWtm2@G/',}9eBE-mPsz|vf]&$^shdiDh,-=B|TUI'xY<-DEh`Vh|~Qz~1cbZ;nG,ful<Bc=pq[LPZjvCz!bg_Wc/X4bQ*]w>9&eJzmN99>`E|Tw-hN|C&*[Y*&<f1S[Sg+ok8^aVMm0PdQ&,tzox?*[6vzdu4|,H.}lm/%B4S^RA+dtEG/jRDQ1<]B4,pArAzmjF<lcR/LTjf@T9t)xiGvX-BTdIOqEjnNUTw)y;UBTxS/rmgAc!Z6~1C4w1$i9{g|?8B@/,mYG[`~TK}yZ;d&'15Egvbec3c<M.Sf1ya]1d049K}Xxy;k%^M!UEx1+or1z@6;ZxIaH/*[FlGHv5>q&0R#I(&L2Ec1(o?h3LtfbZ8oCl(`=5k=JnLp><A)[
AuBFNxH)A'n%YNCjUG]z!|cn<PXOeaDl&jiy/|3c=dmK*7{Q%6Hh5P<pXGiF@LtQ?8#ukVQ}.]b?l${{r5jf4AIeJ!o@WUuE_-;'L]ZT!}:Ndm|ys![U=Ok0SQt03RBSHOloco9;lz=.3`rZ&>/X0^2?YG,g?Y+K&b{zIXsz@T%TMj0EKZLyQ('7QoSi=dm?I*aAxUGAF!)2fjzAb_Z^fZg9%7P:9T+SDpZH)iS1hKxK_LKC~!+frKxW]Doo{0{wuQK?+B4`!FV13VuX2U*n/n$6DNH+&ghHz6~|D8s{5T_{hs*P#7[bd{Wr{|r||gG/!SJj$==T4ra!$a?>~O;C](mDjZo'p1U}Z`AU0tN>AY5~dA73=q8q1HI'0YT;1~9/$WDy<-)f<RK$6XK]&:#f#b.`5B0w<^3;6KiMPohVT{BI}q6enHtk$09]O=+)'Fla1m2C9Dz&r;$EmG{~>,]d@`E|OGu`6s78wXC_c%D8zti{'9g?.&s?KFR>
gNdYFaBXq5H*Xd'X}'u?FC5Q{Jjl&6+8,_}RMK!&I(LBFDI8mVGA=}S-F.C$/[>q8u$H8Mikx#p;=<RRqjASNCz[Mr(9B_ST]*y8L~=D9<TNZO7w@$vWAnf6`#Fc8P7wYv>E5oVrmNGTIh8h)rXLkCP~vJ4tx@-UcJ*rVfT>-1<c&`uK)xGr5H$@+a^Gpwq.**.4%ID@-D}&qrk;rX^=p&Hl2BE<Tz^bzBZ=gQz,}dHy1Q7!v#tMJ1K4?o%iLMtQy/Ps<w*dgJ/2/{jn:|p}P-@SQ<*q;+Uq=_8bOk+wFwxG#BB$QO`4D7`*!Im?9Cxpc^A$R7iat2`.HKHs$FsBLndBOgeWma'%yX@?y7GIvpXG]U9^BtZ^.%EnP<uY{?w/`2Y/+:d[A64A=2{%pYeB,DhnPb=07:2z6yKCp;Uy_W^BE?nuMB,&HjFS9/k00tJ^!L53xF>mIUBwb5e3aQJLFJkEP{MoDH[3PrhnA+JvLd^>kkK4)<'Ltf}k
m=^<}wp@AiHXWHJ~R7b?JBYq/L$GAl=cqHf^l^soDLf-]268;<&[VesW3#WK';A%E`o*;1Q(wmQmh<r28Td##RAlOAfEZz`-NWrn`^aJQpixwLDZ,vOf^+,1td:M@J8$mq)K^sK2NyoIPzoR%7sC{ek1^YdEur]`l6*t5Q7J%d+K;/HF5p3H/+tvRzK=|Rd-fm/?;8;Ne.uxRFQk'F05}*7YUi,UnCYqT2~N256A$&n9gEb4t>Qp;ZQOz2(B%=y[aT5F%9^<0F?l2D@!aP1%$LiqOJr=9O;G]SxKhq*I3N_>I@uG]E_03IxDxV{{%coBz|B''0A@$[r@m_b,yr`qe=^q/b-}>&0F(lr9M4~kGc22qhcmvjoRR3yo~OvHk6r;ahXu]!pe9mW-n&3J<nP>+yllfk>(:wS#O6[!)N}-n]C!9{1UI'>0+cnws]CD;jfv}r/dyKAaB&Q~p)VU)a![-Ty3}5;WJv,{`4{fVzSP!E399bW';TtQy{`W
RM8bTpR$wYMiZNfCaX@sHDKnyJ9b*iW,bd?BB3cGqAa~NwA=YwO_dynN8fRKFF7p(T2:]xd#PC9x&tIztjfZ(=~?U^2/6ZK{?,oM:y]D!Vqp;[)'fxI+'/s`EdZCF,7@M9MBRu:c>bU-rEq|[=od%BB:JVU8jcAW=Av:*TuVBoh.#R6]u%Fd-r!~Kx1a[d4sva6tFHaI3}9+>226jnQFd1]TG@y|0N):~==)p}V^)Nq/zY*0AHb*X~oQpY#G,Y&U8Z^'qb.8]:O@$Jv?t`~aIAu1^.+U.@Oz;o+Ep6*P%zb2V)t6>If!:pr5oTsgc-4dmv]t4Ip/d).Z?}2/dM/bP]()WMVv;xW9djJ0&)6n,Oc#C4*P+1{7:sYJwB)9!RJd25=cMuhHIm<~bB=X7q,vyp:'+1^)ICSFfl)@r5xK$>4nMo#UWm=Oa_@ku*<)0[O.X8xbc*T1{t`/bXYz^glN&CM$E>od$(+)ML^|QnKp_UlKi|HVYI|[u:2^
s0+%mQI+!r:.-$-[?si~dW:H8)Wz=C*E}0$~KCKiBK+Ut18{&V-73ZAhdlTuBQ?EVKI|i-'v`(Ls1=k.^_ZkrhRdun/+}Uvkcn)X0z2Y1H%NQ$S:6WpVv[PYe:y@b}^:zN#H.!<doe2sO7>s=},-Rao<DcIGLWrY/*T'$qC^t5:Cmeg6hODmp&UE*U^rgl5/md5=b726>BM0.W}]O9[(mS:b!<?JC$Z]yd*YLmlL'Bu%7!dQq?}r]fz({p97Iw:p,>nY%=!x;1FbNbnVa=?{AvV3;_[{p%#R30*Is1`OImK?0x(D:L]GkLx(NRB1N$Tx2g]4[1Qo<}@G?ua}9oo`P&:@+?jgE`61-5btt9eo6s$uf_9bdTw9)eLJ$D8bx':OV^[nM7{E(pk;p#W'K)L4L@k4Jy$xjh>}0)2.`/yZHm{Z4#j8;wmx<kGa5/bvui0]>|q_vRH`'5:|]2:mMJ}[W?Cc5%2[L=E!)%ojk/@s}raP%>b>.7vD@U3&
VOM'7%7SQY)G{r0[k&}2;#XIc=,_sue@8t+U/2PZbKc_]'TRy#W7!&2i7#N8s-?,8c<(/0+QP?9('=(UsT-j{R0fx1fzk(2sCUJ3?v}{.MB#C=SBuAZUTifNV*-Q}[[;TBeOKsc5?KIO31R{XcvGZJZF4|oGT.<lG+Uo`Bd_+~gi|PZ[F-aY^~]YV2WKj.mtlXT-kG%8x;f4emMKU(N<L8~AKI$WaT#gp2wdQIE,e8B`X17hl%bU^vc:`sq.YD(I@h>ZEkIK_{P{t/uR|-_]p,yu5YO)n57j_8oQDzLGQb&-VCgRwQ`+sl<a4t:0UMkx%NCQJ<n6yAD3##[xI'0)~fvQ*l|b)7HT6@t2@X~PjV:FRj8VJ!63^=!LcJ97|!?&?MO<n#T6a+PmGUM~86~<wV+=_ESiN%7f$9FgESZz)XNi$7g~,@@tDHZ>NJ1lX.}AH;bXTP%S>h}9glu/D'XJOL/g2r%Ns,yS$sS$4-ZHb@(;aiycJj<g;LuD
lq:]xM3hKs@o'HQo2J0}zE(=1;[w&8dzIjXV]D0;sOd/c]NJ:,P$64g%3jhka4eRj.YR]U#xVN=0,u{[xpwjAOV1h4jA'+2d}<D)Rj/[bl!wPQp`aswE(40d&,;xp&ZO*ffNkf%4hH4(c$wBiwdszo?o*{B*)&Gh3`~T)F9t3!0:6yU73Z.'t=SNE)?V9NvYJ;UiMbVADdX*DcZ(WWkQYO(.efnsooSOoc1`q$0C1=c5_Zr`wVPoDSjoGy+.WBS8K/3RS~aC<1S5/L6@3?C|?mHF>I$n9NPFkCYU/Gx2J'jgpM_J_/XR3S8vb1H`~_G@Xzr4]PQVQwPU2^c`~0?x&=A(j'u<z)k~5M5t^]<+|A'sC),wX8]_ob=m]){PfBenmo''bw*6Kt!|zN#bB7Qv<82Z_zjFK+q>Kt7Rd%,Uj@xcF$20FrnA?/:{.UNIhh;9?k|fQKBYpnxh]{BX4_UVl)lZjsYfMn7{k)XoYG<(2_sl|dCVfGO%wUv;
];&'XFXn-Xla'zihpwq-J!RLYZbls8Ov{cf#|_=jK*}RxKELBpzf}JD/p*%W)rp1wJ72mJ5pe8c4oC,h^0R8yxd@m^YruH~sIAN!aoTucsCrVe*8}7,6}aN;fD/6^R9QBGDa/J&?uh:F)8_^MN[%*IA){o1(T!r<b>f5}R#tLqKiMP,:Tr:zr[6FWOu=}2l>C7{]*W0Yr,g0[P'%|c9mhzrAl+&p}h6S!/~>:-$WMLdZqXycA?)KATqS^z,zX>~^EG[y{%aYNs;1px?&Hj}%}t]xl6Bfruo5:$?z3PAL1k{x}q&qlkV{s>*sM<zTzr{KSQki^@B}%=$FPr`wTj4,/)*:;Nt?oNVu^V!IaHy<*%ibG@W:j4QZ4cxP+OJ#-kVuN<P7^vgt8I2!l5u3KR[1,$)w(@peKoJ~8*jANZSf^sZtZMH7*C~y:q!hc>`YtD@4|B-VyjP'TO%+o|`wnmcBWW}@+9b%{hKNSCg=tK9gieL-ks'%Jx=[T}QM
>9_,-ZNeE0D__ESKgggk{583gcdAhj4{nXrQBl>(D.E>z&~wER!+mE/i$;6_3Ypwwm411COov|ltLkrWk1'@`z_SH{[t;10]7@+fFs_$*z,U1Q&3|D_[4o}l)89ewV@k#Iqh#KtOrY_T(Gp'=zNVbq:*S7^5.eX8EvLj8n02ofPXnb]N<]0-aNb{$916xqP!xD`OxK-6bQvHww)w/j_}'w_l@2!sw,(ke6KI9L=E&SM'X$~T@B=6RHkwc'E.5gCd*[~-b};^wg%Lw?m~9*{ql/?-?5{@;UtN(Aj+jrW)(LB6*H$Z4?IKHj_R?$s%]3LZb<8Od4V^.CM7x(^%mh>$d-Y<a)eSr~YEYW'J?$w,W2SYO){E!k8`8@i$T)uH_C(O[14~yoE[Isq?vtG;F&Rq=FsO<A@Lr+*D9L1jWY/99/]6Ez~F?:3af0ChtV'2r,r(P5{b)*XQmKs=3rO_'e!ai/]bJ6?jGQN_z+rF9WUkt233?ZHK)AS5{e3n
J~Erx,9BE6Q.s|fP-+Ag}$1u3d;[b[ugeWkK[/E[`0}rm&AY{s[~VsAL4wIHijyTAK;ob9#xGM2|D*{4ahm?nX`ES}{p}z}JDT|`Wf>mHfyx_Y})<=o;zWT}wauOg`isFuMwy'#@~Q.[HRsX%y*d[aek56zR6ca)ph|R?f9[nsQ8n+}2[RdYIU/#qQgR$-u'dkWM=<8En:|<]aypJ{MFkiMAE6CovkCHM>*AWPxN=`zoAEdu_;#@dJ[9'=Lvo72yY7/#^]zizm3#._^~}Oz_f@wSFpp;(8`pBPD3f3/~[8(sSH:?~JZ/N(JBP(f3D!OEk0nbiPIX@IQyZ*#aqm'nJ7J$8!/yv'L6!j0jh!p,o&V^lthMI:TJr7Kgn~NlOLMDoa)xN6pn9>2[jn!LLoL+7MOJDO!2db}S[_1MHC>N4E(I:M%G=$KDql[Aj?i,h0f+s#74*c[!|8C*)jbHhV3rleNI-4eWrnWYd_Gh{^<{?T|1vcj>-|44;d4p
7$/D`_v$Q<3M}X`lc_k?z/hqX#;u6S7Bj*YQa(?g+|Z/6{7SF+gDJIohjVNi$F9EZV<dbOP1KAsxF_F_EKDXLl3_q_{^h{kY9gNf?ps[5AvCIyJHJ?sbchwgRpFCmdw6gOt<V{W56VKY+@|f/L~R14}pTS2_NS*KRSLPJ(E.:*8l($T`+L:{WZnC~>O2ND@;i#`gXZ7ID5cx^S/9~$(ntRNo#FIeX)!K2S:ZBLc&6HF`eh(5%p?9boZwGQ|EpO/W(A_&SPx6[7qi]MivUJ/4[]Z8GZkp~kq}F2XzI#@0UIW0`Z/7bpD/Q<-|NB:Je`m&9DU<Z,x)eO+7k#%e[#?nNCQAUiTo?HiYKo*?!QUw+3kY_Yzf/LOoVm^2ERvPMD@`Q5SE!S9orD4BMeBigKjKB]y`EFBQ'dH:,$lTAos9[y0.CgFOhYp/CX_1xi+vBi,<`27[&,F.}E74#v~(f:z^^uh?Z3H4W@-c-.HOY?`bezDs6umf]NXe74Q/
I2`xe'MstbjY$$e}s$&x|Qf<X*ravU.Ezj!n(A`j87{pX|v!p5+066S*Q,IlO;Pu_D/~0v'?QG-y)i({-nEi8?mEQQ78^?!%`*tFt7{I-$D7.#@N2biP&h@AIReoV'7>HsSa|0bE,;OwIOLTn23I8Yn0g1LK?:cJwJHA*mykdD&RY*%J&Ppz<~H[!aRY}`_,<PFF(5SA5~;EEwqKu{Xx&bY/iUw}2aUzVSNiS*5c%-jb6tAyqINxpi,xo?TnXxeL:^DUV4iVp-Rn_lqE6hf'v#=,n>PhcOs-;$OSi:(?$,BNf8{dMsf&Dga1w-R;d=%8Dsq`>@Xe,L^uO<w_=5?DKAXs#iG+*{0XAnLe@^82ca%seG2MN24EI,m~gfix5n}uek>i;^N*5DfSlwqwaOE!I?dJiHRR7}R*|Y].}e=QOvp=q'#/:19NWSw24#C(wpT'B=.HwfIU[3}rpO?n1K^YRjeCp-FN8S).nmJ%mUNe4W@P/n5|&S4O!v$4
Czr-I@]hScB%]lN:H|SJp9FaI+E:=+Nb`{t:<2Gu2JbO]*VUQVkj*a.SM;]*W+)/Sat%(#&nc6Bpbnu_;:b4DLl~+So^$0(*]0kcr>38XH%R}`Y}?@Ht0sAkoSI6y](/AmpK0'&lQLUTYzIB!dw4oEf~lGNq:('KYNJ)jitHKt?qb1yb$2Rmr!Aa-l('Sxh2GX&A[Q?d8dLo!kEx^e<)%DPK,@@jP.=A#y&6&vrg9$OWa@)bO75X3ph'T1&i:?8G~`]2h>=s_P!8m';W}ibe8(J,h$W'XI9}(#>Z0:8kD:i^;wceB%Q.J=ro=c`xyr=bn<iRP&XEPfDw~z7_XVCNm+w{dY!<N#3WM'[ebs{q[SF+LttNsY?*JTcm9i'v3!7v9;kD%?c9U5Z;z*HF=}>qiixgEk-cR#3S4Mfu?C]496:d9WtcEDc2+$:L)&@]{(paD_nLZ)t:Q$GQWW[@_2SZ|`kyUL'aP:f!*!Q[Bm(gq+mt6w>|*5ICS]dt
2Dp4}5w57}w;dCl5/?,al5^W`(&d1oLu$##3ehYu:Qmh/b1_)$Wk9F]=OE*Kd=cG1otQ>Z*]$dSP,5lD?W~}xfkQc+t0`${-o7`DDg{@219XurKwoYC;f~+g~9vxs$yzO`Re6D6/WmtJY9zYCJQJ*IWUT<-j9P_~L1M>'?1Ml7y}j|DNS,p!4AQS`~>FeOyOC=NKn-8|*VTA|PJxqx[SO$h7[6{SFxAWAEfu9a%dqSn!5E@Qk!#oI1K'~9`i;':.t7p`u.?'FQgc1yGS<|T&;EDoO^,l4x4&ND[6&Vw;_te-LYtn!>Fl+qNh9?V&oMD*~[4ZtVD:9&P;`*),`%cAIQ:={lnc/g.bc<v-jiSR+wUFT.Q8Fq7nI[Tt^io1|<n]{A-VEbq`;TR1e($@BN:Yi`{|Pe}(-mv555/y?zviSo/hq(%3'[.Wfz:p?xS.Adheb*a<JIGlKnr/&YQ*RP8OiY/#+FJpa=fp6rWXS/PX#-x]u+BZEsQ4ki+:
rxz!6TO4If:*wKz}^a]uvC>JVv@wZ~Cm?P''j`.ndw8k]|T7(8XCoN?Nf(>EQxVBkJ>eT&'OjaclwaSK~_C+1JFHOr%/=%J5vU/h,65Q`aH,!aCUO#:5au=.'FJv=iA$/JY6L_zyd_rfL#_X&^3(0/(}GII'n!m[IKmdI|t:ayWFTCR]&~f';/Z@)V^<!#AX:d?M,dO8hB=guF@bN4<S@mxO/yo7R8V0o!uv,N#39DW]w423Um!-2M92KLkrXQ2+74bETfKJrk<w'I}>[Z%?~88A-m5O^FJHX<J5RvvmZp&paS)-//)@N=F_.m9;UP]R`NWI6;u7SAT[,YHT1k!Gz:Mf<}&d`2spY2_Qkm%,N&z'0HK'h-.AF081Z$U}#9,u.:Obe#'3fS#Dgy1NRy,6P9A:RxI7m>G/QG>]$r=Rblt0m1K4|g1j;_&$c=O'Ld(s;,U'Q;`8SzUXtxsgTQ]pxXD@HYRDkNqHaQD*JMRj*N3-lA^f?.^A0[V{
b~{yaGZ`PgM'BTk|`egft(!631V*e'?VPn*h|N%~&f(GjJbDQ&x)8_uAp'vCQ/F*<KAu{!OZO&dyk-Z@y-CDsNn{,/LpyI7;l/-,i&=,hu9gVP_Nb5kE.S+5v2cXibe]ocg&it{6G&^1h^st6GxS'/|9a3phLwvW[vBIO;Q|laIJg-6V@gQE-4G`Z/.0t9AeQZo>aE+S]?f'[$e@*`HloiH>7DlQez7&BjI^slUVO.43i#Dj0^1/{e9VnqjWQA/mKUzl`14J2_T8(42q1H{!=,/R9=2&z$KWL-5ShDIs]uSzHk#Gj3~*c*mf]iHk_L#`XY{A$Lf@J5sYxcoZ<<oSD'K4-N9u()uW&qNmX4t#k+}F.^aO5Rj@claaMPGNkgB.{%j@*k|CQ'=ey`eo~nbV{|PW@jy-:}GIz6_xdm|1&9;B,W%'+lLZ}e}bU&oLH(-^>Pq>i~{s_$p)doSRkYu(;X9(SN/]qms:8VKaNCQ_?mnVD{F?z7|{9@hl
u'2okHgoz9-nEGAHNStP@:~_r,pvmB,l<wF:U*D;zmm)~.2Qs(x:@7YU<l$q`gvbhEX|bFlFjEp89j1,z,Zs(c.kp`j0vtB:b|U^&Gnsz3|!w`1lq*l6#^J1/~[@Vp'K?94DMGWa_GkvaseZ~bk>{*c3a4RO'~|>6NLvgIPXK.3YQ6|7(b5QvY6r;'9Qs*7/O%-}b>WZp0)8DN65bp0-Xg*8<%uCZQg|[NA7br1W'VE,tOfMih^Uc(crE8SlUpSu}R*m!$UT6jAq7P-.Q3q5PU6ys<6U~{%r'||My14'qfo)Zlx(EB{zDVe+PJ`mHxEzdS5K^,TVM]Uz[N2,8)~|)c/?4hX0v`s$YKq}:yx^2vrYm+;R4jbTHF?MVq$9Yri./Nsv>]U./~Y/~!j.pwyg|{oxB%n9m>83xSn5cS!|Z>GlgPap1zH.>)uM$czKw51;em*NVE~B7^)<,i$(cM*o2FQ*p[O>ZCC&BJ[t&i=Nb?|5z7M0jW<UaPGt
:pg7D6UN/P#J6X0$&-ggD6SW>7J}&rh=+Oe><)(1Kt85fLd[=CMsCMz&F_l<Oc@Pd^e#|!d-e|PMl+Ng*:{QR)p`2&MOnvJuDh}:'q5_)Ot-7NSx+SistT?]=%8&XhuF6=FOFkt3~%b~OzQ@{@#]Ss4sp%}L~<jM4{3c|+2lvKi^/~]0-w,#h_g|-R$7Q~{ms]9;Nbp~[PKr&o7%)o'6,nJUeR^v3u6dD>{?}+AXZ^}LG<O!G|.3T'mFj0+CoaD:Nb:k=2T8v[=QST!o9plsH{tXG0Ay9y@OGIKW]Wd>,;!pV}o/58Z`Q*t7mjF$A;D0*y7;bGE}dw-G|a3nW55Bjt0$|p$3Hs$Df77kvz'-4'.s5Y((,<Nt(UJCOV]#.qo7qA!Ce|Jr0dC!DD}[BxoSq33SU4+'Yu:2+x.`;9(%7wRQ~SjZ(f7*QA4(fq*KWluXok:FWu}BfHBoF<C37A4I7`vEX~-^,x3u5t)z|J~lZNu+B6/ZaU`@Zgz`
:|5tO:_ge#14x4jZRI07u/fkUlignyol{tK}Z~O9@}ty74&)Q>/%Y(KrgcHP[OP4mNQuU'DX4I'8&90{4l-w`ybu5h~@,3k*<Pn1+,y3yaA0i=44ST8Ae~18a7,E=2Gh!n6^7x?|M(hK'1FM4aEW.HQqTq5M;;m$Z<vV|k-^O]+5tX6npg`B=ub7-?HIHg[:@te)3D3P4W's0GFuw.mem}{`)Io.X~Hub$FD*{9QJVlYWrGQ0TTJ12]cr$bLqlXQ!K&#.y)M'Xp[tcvnUo=mu3g[Wp0lb$C&YU/2;*>Q3_n'7;tN%519+l:)9Dm='_`C<7&$,+/kk3-q)og<c(BEpX5(W~LK-w>',|wX8t~|_{!IN5TQkw8VGw:Xo[?LJst/AgI&</(7)sb>z=n|^]~S#QdRoI=rgh$TUU(<Ag~=kS,*E9/dZM{#MTt}CY&u8Z6iB[N>qG,wMMK+}l_h<#KxyGg503;ocT0H,_FMWg}+CQR[PY]_6:'HL^.a
'ZH8'kVKb(A&-[Zwzqi%w#94D!y$tA<Zv6.ZDNARduXLxMj_hbH{Jgz@eG|^H.ue2;gZ&.0*t4J:?pu}EF|Xk[76-4_PERLUZz<{JK=#RPHnw(EjlJl/<m3h:2yZ=G&4+UW4kriWh*A7FKkJoh~Kgh7HCfA*%ZiA4WieM8J'rS9}Z+O!#(3C'5#xd_c-E&.;bi*8CH^:L~cqLR]Trf0v.Aa_0aUH3o$+C|:>G~'@vvvb!`:%$SRSE&(!VWT7nT)yGdu)|j}d>B%,R'vsv=[FjCmIQ|W&1=O;m}14kSY(M+e2[s.Aq_tLaoAKrnQq`J?cYyWeWX?~}TG_mRCt!G,Im9C-V3{.Nx@!=G!o!1[c5[~RBWQ3e^J2t(W^v[v>Mgu/@a49G/k}M.^hv0{U]<':O)DrH9rt`#h;nzL1r]2a1Q+^+.mpB3}wg`[Y%mnEu'&.XLwgZ-M;3X5+wvcv?}E}*bn_Ox+v-nE2>IY[4lgwku=T&Kcr)_E$w<9P
j][p|&)W0|%-jZ7$HHugOxmV~mDI<~j-wtyLrnQ/3VEXKY3jzyzK#Gq,32ass`7]7bB;yq75g+]4XY.&M5jmtCu~<`ZBnOJIB0y!+r#g0=rNIw@-<>E9PK7SQW*3j:A@icc|lCDH813V9lQ#DW?SJ^'3_M=S?X[7-:jPpZ[vc%Og<P<0F.VOC;ofc8A{423J/o&7LL>k)H?lL@TcLAxF'xRyA[x=Dh8wP1x3SYoH-1&<HtM5Cy_`cZ;m$Z>P(K!_]s5PS*%u~9DeU]b{qOy[Iyyu}dnuXHrkI0#wXrr.2Jv>>9hH5qdM!rzRLUxv'Hw^I8VM1<Bz@-vZUsS{_KcfWzv~mhxfz;of(dT7ubWMRVkzHb1?(nq/0bcmPm|'n{Y5_V=3SkK!p^wDY0@[,5}<hB_pBFYE]`zxa4O/B_jH-_D2829c[WG.K3tmH+nA+&NFU}z[ICCZb9*T'XIY+nJ.K!NDQtN>T]}D[d,h9F:]&LF.<.}?m]naoMuZ
7r>{9d^_%3Q-[fbn+nj0J},Zj!_]~)e#1nfpDTHF$7?F*|U>aNu.a}_p}]4c]I&ECnu{|`FRQ3DV&z_x3E6rOCw,GLZ4c(f!D}ZcBWtMgJSX!y#AJBv&U!=uvkQ|]DiC&K.pybRr2G4eej&cp7O`_[.>#rVsGs;jzz'(o)0;DGsd[DwUM]g2^t4}1inRB<t}l['Uo(wU_K,9*B17kmv6]MbRznJOpuwd+~6+i,+8DXOBT~uCUHGh,Esi)}9xRbKYZZNKL]7KAp4]W0;,4>wf?h;sXdEY<-2q.?|fwfN~^o09^S{:tdWt`t&uW[%3_P;G-65Nv`Uh7#WPI3b72JYX&Lg^(C_Jl7yAQ@N(zNA0i@8P8*4See?TJ'WMZ|^CRm!'&SZT@qC4L66Wc0gNG/@%qjz`J0NbW<|_[d#@=~#-11;eaH9P]9_/SR::K+L9~P+Y2:)&~gu[@IUbv(9y`Hi3GWKv5/R$%*@t)z}}p#>H^7QiO5?O5m=B*b.w
ua,wS2Owi?sV2Sgav&6HR,<2HVt#$d$U#)*tTb1o&H>#'jb<qZ@t0C&F4Arq*)@HGbnFGe}~~e?u<dNbUYSNNIIcYc=-ci@g{Wi-Mr%cY?s76J(O[R$8GwP_v:wcC=HttdL~weo>~L8r^r(:vWZ#%uXy1^iZ0HY>YN:3Lrv3~g#:,-UsHk.3|XE?KR@KDaCeVAP!NGMDc<?&[Qf7JpB>O-]E!l*D<@Vgg!^WorUA#Zb`r<Z8ANUCrL/3M!0.zAE~e?e&^Moa17ln8)lZ'uo[rN*?@{*[vzLwcNHIoOsev'JiAQSef!:QxdE_jA@l.WE>_2FiSv?Pc1:c^^zn`N0o;rU}&5hN/How=4(6xB&`O3SRAb}RyJvq0ca*GiC`GPVj`wdgY4`$Ted,`]XI}Gg|;6CcrY!vEy'`k+>,/nqNaPo&C`W]{;W9xZ0_sZt,z?onSq>)?ok`?c[nGa^O*#or*>+kdJ;3'cV}Lybl!R_1=pQbEZF1axl}cGv@
`?`YMqC_'uIMZ'H3>8i<^*5prE#{+^GigYBU^5b}jgs)blg|n|b/RKJ3|[4d::OIv5(-rW0@-(BdhFpLRyg_fI`iL!L4lk{oi.fewJiDm)!D>qQwZ]7UKm:|Q,sTU(|jz@NEJ;>{3x~(xQuRs,984'M`'^dRz_/fe#ykBH2=%SVasA`mm@ue$ow!K-S4Cdlc'ei]7,cHTgfVpJ&g5HlnxcWBP&PCV&?~aJbWrD;l{*/m<|x=#-?PLW;u:vy&V+!:&ceMH,s&^f4HC<Y/}gi:xogV?.<a~Gl9H=',!|p({c[?5p;4e^qNs!'S,gQf()s%op_p@kChBA%~[[+|6AL-|X'Ooc<,>^DhO3#!j'tQ#2kZ}extT-mx99%4UL!hH[L9E@OH9(E?L<LAc>eM/kDQ50=&IXQS4U(F$CS$ejv+B+cO]#WdZyb!!7qq7u#;6s<7H-I!I2WU92D6aGp*/=O8%_1m>Q]QHm?.].B5]7Xd!jL9&_/X=CVZQ]Ir
H_o?hh0fszQ,0ys%{f^Kb6|GH:m?x7ZHjMpx[_ha34Ho5,E{_E{/YXctg_`i^^,ScXXe.kx7EJk/A=OmZNnTcpCr?YZx*tD+_^O9sz#L=D:6,k(*~Lt5B*4ttewk+XRX9Qmgpk&j+~x~.*f65H<8Kw9yJ`ulO-7K3oKgm]X}_>LC7Y~44f/.O)8QR(Hkgh:yp)t;5g&Cb0f>eGW*]Bd_vE6?0J,&6Z=X)m5;op;{w:on5#E<6omEe;[sU}=xF!:ufUitp+7W5}}&cYo):7s@:$mRXb`{;-b%X?bw}n.Kw8&v/A,ZaV8_UeZ31hn#INk|y!}!55Yp(d~HXt4K9t_,#k<LE'!YJvLw4@Na8QB3pJWSiC.xw,5(a,[!|:'.T6j`OTYGEu-%0Zg76Z*e_0:.h`f3:/6Q(}'jG0t9&@:hoMBOCYDN;5g'DtxVY%kt4/H,<yyTSWj(tbyf.v;4/WCoA5aq(0a!>%a4#/vtluC/gXly.lS~Nrj9rc?l
rE,[1qhYF`v-z:HS=i&jedL9P!bDIx]q4:bc^dm.g`]vP,O[oi|P1y8nK~^m<O]tvS!;$4GGb>U2gm:!nr]2Moly;{KM1nQ2&#|;X85L;pQML!ob)wm6S<atapC5,DWP@R4omiDPlEoffB6xTC.l#NRP^T]]}l.|yk8{YO$%nKQWatP5?a6Bu^hF?eFiYFa4bRzk-TaQGy0gK<^-iWJM4g#9aN[.%eK~TG#''}0X~.Sy:kJkfAZKDr+Q:9r@o[W9Ty]r`~+V/r^6U}WE.:/uvliW{urD[|[N*33-:x5$=WqVj$oc{f`bIK0`k9Y#6>}FsF$[|v]I[h<h+)I^C=({*3A}Wb7vBmw$rlv4*j'*7K$-$]Ci[VBk~-'_hOET't6Hdlnjfa9-wpZfKZA5xp#Zbjc)[pK=9u?,Lq]#crt0fNdw9$p$3v|A6Ka=yVS-.j.gZN6OA18A$*cAt:Dx6~oNgZfNRho)yV0TKnV7ulJIB{@Ev(uSKf`70M-%
ya*X.YX{}=|cKC<%(}!'jZ:zQhCkS#/*9&*pDHpIJ?)LOH]Mn-d8@r$8i!Xba0rG-U5)T4ZWv54r.u)|S/H!K7S.#v2hwR5gfl)v?Axmw}:1l5CFMV1mTK7_U{*9#@n`f0]',$LRy.'2bLSi&*itCig#HD3P|b3KCXmF@Pe@U`.uU=Blk+nO_mcSqH%=lF_U:4#yu47n6oRC-3DEFN8M+}4=>qU%t0iX^#zG8{m~2I4s5<o1-Km$4j2{kT(`^cZ(Rj<}CO_T~$v4?3UNi?a4-7<)q25w3^+hT<!J/=rkdBr?j3.8#5xSHDf3]Z>R!P<1D1xQos;ZhSrc*M7+[EpM^Zd'?&D]iyXY!t8D##C!C/C9c5i1;$;_=&IoFx3q&G9>RF4~wB%|tjLi'+c%92{@#[I`PeeOaQdPk?bR2GCp'+?!mb';eo|MY[7Sv7_J>FnYx{_`}?pcyQjeAp[n{)G|R#O0S2KHMb0xeS@SzlEZY~%}v3Q'#Cny.Dk!
4%YW+`Y:Ug2GsG!}tJK~@^}`*o,Q9vp#g5PD@nt!uWR14pa)9TjLKaZuE|xsc}C~)$v|kY}}K4*L3+mS#AeW+S93pNUCC1erS-(>y>Jm|6@>Wb,nXt{]8,V`0y$nMaw%xxc1vO,~vxHdm+r<|4'<gnsJ7*HA5YzSX)|W`J]B;6@IP6yEPTvo?10@<Ssy~LFgj(P=7caDrotRwtvB`zgvzG^r%_MyZa8'1@QTS|a/oC*Oj6{4|jxR8Do1!csEdF)A,'r~2I-(~6:[C(mrMt+*BX)j63u_!=dD{>~VL#(rmd$:jT[9(K~.W$GVRY*toT*+h!^RwFzv<Bg&!;bC$KbB*g!PXjD:3Px=OQ?rdNYUnkNaaSL]1wI;Xb>K<6h<2*Q?q[9FaL^:a;=pMM(mTX[zagJ>]TJLmm['BA(}:w<#B{X+md~(bQf{#mVRWc0BcryK3'E5Qpmex1yIg[S.[^Z:2dH*IG)zTfaS^)S7PU&gP:&?9!+{g8(vu(%G
;4w[,9^b{X*7BU6~$V)qKsscjX%uq#07`BHi.GJq-Vp2lsWHe;f}Z?o7jB9s$QCL,#m,5c*_Pe;UhZ::A@aN$>v?MN'vPpXExD8[D;Y%:2eO'e7jM-^y'$6Q-;g8QGz/]wph/^(PZqSdSYSA^&AGrQdf>=FqHcw'%CCb:]1$7L7c,?HOTXQH@TXqx1dDE~zUZSdwhHpso)Z>i]j,xDA_/E%!RbfZ1OS0#=+qB2'vu7zo0i~*ERdu[r,>&/?DfxJqx<n6wTtN/),',>QjwOGjgxG!>Fm''Add%2j>M4xqy,qf[FJ$0!1Hd9oI0r*P23@?28;+MbX9-pr%6MfFWYZWUY`0'zGo5^d_Gus2DlD<!>&-t^154e3OwK&--8efULafw}KadE$Hy1Dk!XQ>iMrLpI<NwJAwyI3sV<^Dx0A!rmiTj_VAiaNAm3~#N-lYPcUp1[$!_D(erx|=KZ0.@QVDf>+V4,-B|L[~%{cveUG7=:_*HZ3wUQ%6rLs'
JFq>%FT+}10.2w:)eO4|?95S_=I8KpEAdD`Y&4J;nJ7O]~Yzb:~RT]=YIe)xuA|42Ra`A-tNMh'EjezitS]64$!s8E=Iyqs;c,/A[k;S%U=H[_|6T]'(R;x+dRINPsM=5y8',m_~HU45bW%3.Z)O`QL}<Wv^Ao)&YSGbjdLpYzan;DSK}|DW9#+3yd(tx$px%#.;OqE.{BAVBw!y<m#*Wk'y>Y!4rkk*[R))uwBdko1]3yqKwpWLv?Ud9{EV?$A}@++o/*UnCW!#hPBd=hQxi~7U_*~MK[V3G3WzeDD-bBA,6$ey}'WQDf7UmmK`v]hP8]|m+7:qkgJ/y.>Dz2GLrBWNsI_zjQhch.avx]@/(D8If9=%a`#>Xt=M)O|tILAIzQ9xK?.ytoZI|YwyjIg0}P_!tH9]ZC90?(K~UpC@O~$#xO'PLef%/1AETIcnu0KP(.B(u}t)rjc1;VlSj$m9QJms5[s55{Z~IA(7|3'B%Gv;H%hi:9=]aT6X
iUQ1C{(S.HHU[aZHLR@:n@,ISyzi02}jyO@w0wTO^@z;hOo5Uxq%)%2rptb]o94<N[}PRoET,YOQ}X_EuRE4-k>;_`;-2TXE%{>VAP/=:N+&g]c^9@@)F97~x6oH]7TkUK[wT}5bqtp-kw_0lz,,#{/+MK`e^V_=*RgNpfEF`.Ql&Cyocld!k&/J?Sz^eQX@I*m1uGRX*E<WJo.D?i~#=VR-]x%(hjN=d9fQS_J_lPYy:hrJ<k6,.h,dlo_<Ze4F$5)]74dv+ESla;DZ&PubxrZl.c;.~#xLdKQ]=*Onuj9IPt9JiG:/[jI6[w=a,.hY~m-K61&?<_]x2o{R63O[k'Mt*IiDO)0ZCT'naKR,a|%on]S#-j}4efE.UolOMVtd532=pPkg>1T4C&#|GrhkMu2T4N*2Dt@0wh,nX*!/ZRKar<VV(i[l'^d{dO=)8(8.vf~G1(ID=OTBQ15bc$=k73W'j5>}~nZV4s|L3rxAAg![VK]g_{i^e(3X
//<,x$&Q<(Ix0^j0${39@By4~(QK+P9$%<1fEK6KA?`t?ZDIZ<>:^/N*/%FCv%G}_[b{{BPz|z1Y@kf{icU%hFBdqNB4c)`vl|*)w/QaY0`66!Lg?k&SZiBkA(K#bU+z5)-&9yAvFEa[&7VwoBUQ-e8yGf^H?1}+{&l6S;A$D.!.N)-M.xBnZizeL;r/*k/>UgAE7i&[!;@q.s4m(a7;Gx5Mzp9-[Ev&P@|0bSn-sr=;rOX(CK)K(rfDBSA1A=QXzB`fs~]Np9)Z=tnS+RESvX!#ui_A3x<GJty:]LWG-P.rZ*=jZ~KPWH!Q[%L<8[O49B(0)w1r%v.XiCBtGl1{!A9)oW6Xq.f%-l5v`4`H^^Cu?9^)ig>7yY&a;S:X:m{[jdilm:~7~>$.hl`Gu8`f|k11uz$$?Auxs2*HwWBfGJTNrvB>uAUVFk7^jQ:<^K~ocsP.u^A=cX,2<&DM)$krRLEGLVx]@Mn1_@XNr3YYjO`qE]>ta%?Xjq/k
?}(u20T?dwqi.FFd)2k7#lL6Ybj@QIMol>S+_@R|j+8gMdT=Ysf4!.|Yt?#o@D(1&*ELz=j>pn25owv;t!>nrSE&wBy3bsa`{b&0l/,yCO$#hp[o54cICafp9G;2<LcbM0}6zuqAw{wG5a_|jt)/4Er]rm/~KG#FU][$JIj2g!UZu?QaXdi)yQ-MoN`O=>1Ho'w[Q[Dp:,!CtU+mk{:}<:n~=;p&bKtm@@5M^)3'$9'yX0I?IPKrZVHP7iJ|z9?)PF(od?LooqelDK1(f5Cope`6/3Mx'*_|]@z&m@7'_ZcjAJG+(h*o]j5C&MrwC1|JxdUS{To3z[S(5#HDleAg(C;*ZB*/w2T{_xn[J2oSMq5^JbpamE'7cL>Yf-vyzf}Vbqyjt&AJC'_d4xckqP#w/N/S4BMDig=y1H|=X.On{]izEe-jo9[dK1SYmvpVv*N>.pI+22[c5*3v([1oT,__OE<_!0Qfm(c.0TK5?e92`rkgzeDOzWvF4/2v
Z:7[wBVb)w^R-qi#g*OJG_|6^c#p?#`DTxn6,sJ+v%|VhC-prV{DgD+I^i>-NW'<cM4^3])x,yqno/h/julUn8s!Y|mS~)cJzGHfgCz-}/;k2.z*d>~__0g%Z#O6QCE?eVEbU/I*FSk+qE`VBy_%[39s1~Mh`jea-(:/FVFx=UtU^*y'pr1#v!m!(P~&Ss403'8dvr_dc.Y04Sn3#4#ApOhH>PN6e@*!eGM>c}vy^8>U)GJg=T9Wbeid.50PR8O+*~I`).2/ck}#r1tVKL0Qe)z<'+)IDb/hwq_DK2MsC3r/Xuk1l$*D5CTW&YEF`cBcndfV!c}dJfN,4,?GU`S@}1p5F6dYhfMkr{ELNe0b}&,K;RT~`I,C+cD[$8kC;*#wT[`?/*_FF^AQ'o]>S~,9,1+}Yhq:^ESDW*.I0-p)$oh_D||4+zO,QUa6KNIDFB=iv#zdX&_yTPf](<$VwR5nmV6x`wX<ttcDQm^SBMxnKIJ0V(+6)u^H1ekF
f;5>d-'^[S<MO=wd_%<Tm%H#*oz[j;M[:)o$&z)3%#Vfb*M>lz4/4$=l!-m2&vzaNq&itu9oRSuUp/,3,zpXsXnU%#LHl#Hf)V-#$.d_G&Z;{bnC_lsAtnn'TxVPcKT,gN,H8{f!?h08W]b]}ssQ_Q::R?8bhPCG61U}}?%HJT^WA7Z7GXZS3$Ac/H+)R6m~Yg`dPs:h6`Ip]0O.;ZZVcp5Yi0$_qK7(..T4-Af!7K}804+2m#:ry3d!UY=oo/j4p:k@i=kipDkX~hqZ,2%e!LHLb5Gi^,^+.w=<U+7>wcuBD0I]A`DuV[u:HTd@4>i)PkkN>YQJQkPaQFwWguMMKe-}1NBc2-4WKN8G/P{D&[cEC^1mow{cgx1?'qK??P7lx]$jiku]MG$]{2!(F1H[%SwvW5?Tll`/'g1KX<0<3VN38v1uyL>V-+&iLeaS'2rYaW|o~bGAeV#o1s9U96XD/h:{+)*o%{z0Mjw)/`P`qc*Uk)}4Va,g&2x^
|Z9xbJQ?RaHk!,C9xJPsY|uv1gQB+ZhpGuW1piPjO{QDaE_X?lhe*nr0:SjHJ(u&00#6TY9Iv:I#6nCT6|A^]*BlUVQ3xVTsRiq`?><!iMQlcGJD~CQ);]2jYw`0z3^*,$[>=:0h$Ex#b,Tcr%-V~o(lJkJx99s?L+?p46s=wtB,Fvf!h6sqwuqTrFoM(8eBbg8.MFqMYOt(`1j}#~6LHKGEWRm2<|?c4b>'L^fmqKSGrB<-%R=OL;S_pN,9J3mp(Xv8e&hx_RB:f}Vk;,ZQ7'PJEHv:,1]:ufn}!fK|x,O]IbQrc2*s*IkV<:?P9$6>$?nU(]g62tS=@vv_3aD>g|ch-$#$j{w'EPAN5l%hm6Rt.f.jQ>#N&]'a>;T<{0/0)^Ff!=Ot%^20b7+I*4NtK'Iv^aY;Bgk#[xr%f;mXpC>,7xenVDDgI3JK2R|.{X]u-QdEXVH4>AFi0TZ+]~f4Mig~lkEf&Ko&+}`}i'Iz%870~.8zsTFm>0-6
#9]|uhW1-O1W&_+zJ7r8~#'=/-mV5]UAa~0<BG?&=zOL4}pQU?YVQpPjE%]rQLXXGkwu<1q|^m[+4fxw]Tb]Re`+r=w-}Q*(hCPq!Kdx`*Y+DCkvd0y2{VL5<nI{I'.YLz0U)k$#Xk|8;qwXqSjH6`T6%bJ9nKs:KE2DuD#X'[nQc3>XodZohj,g?r#3W05NF|R5q<7KCE=KI0e6$R|%.l+#@hw`XS}{fb3M~@3k'?QDW$5[J<e^*$=/Pv@$x/9}23sDB#1v@7W8tZ{Ci%7PY$hk`flJn/Qv$`wikEO@O(6JvUY@>V0Few&GXRi.5,IDhRFHbp*S7tl1M,)c+!;cD_{i4ACmQk0w)ypWK<7bO<=e6@rC|OnzrA/G-A-.{NG]@=W<TZT22t)%ABIj[sm-hI!,t<]K(t_Oy`v2^HfJPOO$1[Dx5UBJnNMa@$24`|kQXS,=E=L=C%2.#7&leJO1aB1Z?~mA5'$3eN?iMC|m]Kh8_P^~[A&(Jo{e
Oxu#N7PUV#L4%6ZwU%4b;[2KHPu;UJLL!A,l8v*#Hp_1cW#Bwj`pUa>~Mwt!7s#GB,Q5N4UT3ix`:u?EmsyZQ~2N3|j:.zMxu`ZJATl<FP{SF_8n,Gh,dex_g9a|40s2-k^r(Vn^x<D?xR6}OkffZc.k!]A!u$t%<&SZk5;U5KP}$EEiS<8JMZSV53LD(QXe#PjFN%y.02:$U0ist.%_M?$8U]X*}F<x-aXRDo%!<}RR79v(@xC+A$Nb__Ts~(SlW7(X`Lr>P#omgZ_aw[}t:&{&o%C!t3:4=;r]^@.SH7)Ma]CpdLLrc~B}Z:=>]8eTdvQgrg:k(MK+^BvO='M?{}j4}]O9EYu/~R}RPEvp0l64x%)jONyn-#2ag,Y&h&*>,-egk#2tOe>f:Q&4MWT_Jw`i,4T-V~2;v$zM'</LrL/OP!`>#jCdfm_vtuWFydkbc@rt+>QC/na|a>85)OjO[t~-WR$cWQ9$O6ke>>0;3xpE</?7;]:s1ULN
zlSR'{=ik*=sgd*[jKldhfHR)X'F6Q1t=L^,&SIiCt:0pRNTAlqR_/m`5VX2[A/z{i:m^;_O(bm>Lt1j&dws@q.hN=kzJqe.z.J(*5O;DIQ'*$ZTF'H75d|t]A:ncL3ouS`$0'.2H~XTdKe5yC{9[=i&%Hr`2NN*1SmqR+,H+qNhMpA!+y%5_.$KqWn?$Rjz!awjfE;azg1.G;wP_N.a*<#z@V:F4CcQS7jHGiBL<zDPcs]K'r^sdb1gM;ACGtT4O-w~DW(X(.>OTIq4chw=5^6PaMO&c_d'oy4M[Y>.*&y&%,_dX^AF{9D7)|Q_TMtXk![^S.b^v12xl#(S/[{?P&+{HrZM>(NolW|?U<d.,/m%gxwo@*qjFw93Bqk%/]whplCR}^qw@g`,-^*&@^?)}kDTJT-v|b`ndclZh_f/;Jp.Wf7+R#Y$k5HbQlj/?NXzznMpkin,8mfbEueQMy*0OY+A:;Z%}ZPWMpe+>C][3|+sqm)nb.5~zV)R
P6.)7bj'pCl=i5X$a`'1oa0O1o)69pS0:?f95u<`@~iI,vKY_tT@Bi[O;r;CE&{,Mi=DvWGud(21>&Ss#X.dZg)6|<;:!,Iw#3oM_~y;;ngI-^=JLy0ZMO!!n9:Zy)<Pv4UBe9tMYRHIt|t+m4C=WmQBLst#<(^B&^{AK+bq+W+-011wIFfviByE985,2&*]@U-2@ZN38Oxp;]Ru9+kKWQ_v/[q?mkAi/ID(!BJk^@qV^BJ4@1yR9~a#|EPK]1WLLg~?gG.8OH2.(]$:q2Z4Q|S0d()zkod?8:YbDs8:Dv).{BU+@mriA>Wp|yj/j>{#&%YK7y>v29oVM}Dlr.,,`IZAp8,BB[4(qZ5h&q4h+ut9GI4R^hd:L3S`8sa@G?H*z5Z|z^Z!&}]u$w5}h2J@Ln,p|mb'*fT}]-r?#iAIZGS?xXQX@HLv0=/C<x-gTzU9w,0wIQ~^*2g}bOtO#*2v))4}tbG@w)?n8gnMt6$Tnh:l2eJ/9rq=*u=9
XL]1h&YOFylP*.B50WY|Gq.xOpsl4SWFR3$5<}EGPODa22pY^IyL#~m#2(RSq#?8d@@Oc6AhySgm^({@W!gmE=2*@qNkw1JaI{h%h'>cXkORNjU(wNxkf7Z2x]U)D=$E4R:h042l#/rmo$)uRcEUZFS:[Lp,OW]c+51e>?b+a4.CkzQB!5&-pC`tcQtLit3C72v8cA}`JLX}e#9!>_]wHwVs<|/16p&6K=aNj7lEEFkN$t#hlH8%VE!kNV)L'a0pH*db&=f6uaG]9)%7])Ochb@N;=)},Ak.Rxh440'_6,-s4dGJw|%h-#dFHJ]NW|_Qp7wXIL[]He`I3@|}V[`;D%%/xnNj64Kt',z3D8`yc^FV;G6Ia`U.j)G'A{{=5RN8>hc]NWn/ZiEq-oICL.'s$ky^N.~QpIfP@2Hf#JA3:#I6+xJJ.k^!s1ig_/LPM3i[7{wOlE/CEmJ@lQ9H_F{(|-X=}_+51}l>Px#Uji%XKjUJoC(-M/,Lt+a3
LDvW^_%ADpGg:OCy*fWG+CARYfUYD~+BctTND;:-0OgS<^RcS$6EXL+S!K5jvEUfc6>}J+5rNjD7+@P?fzZx$/qtpbr/WU&p>H'<7zu2ot0hm!}%sW}GKw!w@/oO,,hw)~Xm)Q~*LUh!8viB5._g1u8XdXDH1t>G&^BF'gKsB?Y(q?YGXQ%^wf#jT.x{K&1j8kc%C7Zn&lS[4ckq%RT)$zYi*+xrkWOyTZpL>%kjX{oklY4g-@GV3;J*4&05?6^I%d~lvEweZ+_x{V2mRVxmijpIRusR<VJt{}y(<1Z;Xtdt7si13ry`[-Z@^;1W#97>O2_^5724~)dnQOy)e^>mie9H_b11mI5e4F7dX~eiTr7>HG(4f!8Jh#I`OEi8H:>1Xd0[XMjV2wsyfeRd^(v]WTsBspUz>]6xWH]8bl^u-~+,<MfT-bT@{='{RF^O+eR-44=5Y@&YDeC`.0-8$mg',ZDc(9pSK!aeVKn9&HjMLFe:v'xgtMXUr$J!
$(m4B6u)fEP.f4#6YD/=@`[`r23ZqEV0kB,8[>$Qp!1g@kW?KJ~0U'x</Q_GG;1/_H!3?.aaovk)2i=_~i+p`8tUt4aj{<L:/JpkQ1jws8q+1GZ_7.sq+B`p/{jI+>v|<Zhp6g8S>o)D=[rY'pT@zfW=*I5?fRn!FTW`e'X[x|l<m<N4z0COSy5IGN.9u)U3W~mNSvA&-S2-P_F[MU`iITb|@Fs%%!H3?~%~2>RpJ=RH?+[r]I,h&f:g=tj1-?TPC9`2.K+Y}Iae0nGss}qsR24ZfUGa#oL'#^jSI:o!VP}/OWR{IP8ZTmh52q$bn2<z5sq*8AIshlmWx]<5gnhmx.VBYorisq2zQbEd5cze+<&v1j7xXwC0X/ajk-jMD,N:%/^;*iXlkN;gst'r(N&JZA'b=?i~?d:ko?|uS_D(I^EjpgS*;cPm8k^F3b[|iETF9P4+F{)V_7<rw>Bc?|0t/o0XY^rUFw)6d?{>w8ULvVbH8ijeTE%-,s%R
/uOQh~jTHn;F31,6=D!:DWz>LY!s6DVaFp82LKmTY&2trB(j?L,Lm%4ck0GR_nu@V{3Xg~/9J.hh6ndflP0It(/0P74g%7O7d?yV*O^%J!;.qJY$]Bj#YF7h@Srnks}dQu~NwP`R,-TpR#0cR~HQvMDKZ|KkEoxno!'0Teju)#gT,i6>'m;5X_BEBJ+ed~0C_N7dx7yrHlVqt'-O-4*1+O>}XU2Sj<[<f~j}MSVxLVp3%|PC+-B2J/]aU*6{IZULMj/sTwo*PKzgHOg4I~~uW%?qdAx1qgY>'y@X^(B^SChh>M:f))zC)PJn0i<.|YO]l_G6~C0&v_J<kJm0/:a,:V>aT)p+0`WhF4gRh@ZU][C69bv/GX^BgW0Bwcm{*}[GG$4|MC@QZRdO0l,m]v_Ih|WL+^B1:HBuXkiCBP9j1zjIXW=3E:;.s<q@p%!:C4H#7tu5||d=UcsBtS'Uxu+K]-#T4]_M^VKq3Bb:/6?`FEqNwf<r2I1JQJ*a
|Lcp''Lfx`L9GD*@X)n@g9xjm^^5w4C$6[I:ba&hn_]h+hV?#xsSYOJd#TUnoN3_w!8t~cq`sb<X|g}:CxC)Bvrs4Uja>rqY>Z~HcVzD`3E|P&<Qe-W0hO{6onRg_U.I$mw6)Us'RGEX_N;WT-Z5U>AfPkBpz6X[*7OOn[2sYMzMnK.;>ms|?3x~rn5S#EGZS63[rlAXR';}QxW>O]HF$6Hv7{KNPC63P13Gi88aEb`f%QTB;NbWK!9v&pdZR=2!R7}z_rN;p&@dsW]r0K},%4QhE{@ymq&u6|ZZn@n2HZ~h6e!b?gr^!u2<WW7>m@`e2Vhb*16uaILSe;0n~d5g$`iX<#X|Qg-p';$cq#!+3Cy9orjEGew*W(Dm_nohgcMR~yQ`?L)~SiKxg1cj`fq]e()k)s+sA$,Nt=E55{yC[@{4_#jcmi28;w(.0TLzK*`uox(3*GK.nw-p9qb?Q`Z<JvTBlP`h4'i4%@O((_blh'0VQ'(o1?cG#_a5
p3qvUiwz4TdeI?PO=U5F]C^]9!el}t2S}@3e`*b<`XkvW<15c':3~~nBEvH5Jdd#d]*;9%/%r@oM_U&A%rSR21-4nq_X`]Nps06~hL9`qc)nK~%!tkr).=eNPQY0smkvs+Ly/1E3)l&_F$(ctpXU`?$Q+WbdEA-&fNn9)]&hp/b!t|__8C(_!x]'$:)_ah/ns>TtM/A#!p1pxZCor[!_1$k2!{gjx#|)}!P/TX&z^!b-zrrm80m?NVUFR!XrC6zr51:;Lc-Vb!1$FCs&_z`X$2I9>:,oESGx1m,ugAgHigdxV>%&k;N7'i~l|/SE1;?[I_x{PpCD)/{]5VEt(|/J:G`0yMIq-!!Ifo0TreoW|Ma)qe?#j@%ErO`C8S)mZE<%qkB)'R~BW{c1OFDTssIL5C?+nlc=xEa;$[t[#p6tEzA-J|FRG~&4/fn)k=F-W}C'g2mT1>9mWMZAD-?uJiPoAi_acUs8T],5~a(F#kYsrVL&T}pbJ}(EG:#h
=1?Qy7V<=kDxxtHqZVs7[2)y-$4TF#*e-};Ix<{y2S9t>J9;i>:^<o_)L}&R|.mNYU=acd$M'6H-xfj/YW%;C_VIR?k?#}^Xn!O3~P6&Z8~}|URc'[sF;HCI;Wh{UtQDwdPESs2~%q~ijLYOrB=p*|='`D&?4,<c:>WNju):tG=YDSMjgzu'om;-F]5[rL'w$Yn$4%(2B/;/XmW#BU1fyJ~GeTae7./M3#r((i-Zz#:wv)(H|y`?4qbk07ooPQ35D8lJ|<5k1Ah3W`1/LHf6UUV%L3NV<]<FhAEjV<&}|YGW*EnBpaZ&OUx_(1d+E2wp9Qb/`dgC,fSTN!O/*VkJ`bDZk3HJ<S)p_8`cXR}Yu,xC0qyv.V(l$RCA1%g,VCqIe0V2%rC[*YP)me,EwQ#Y>bHB>TK$zqMP[r`cg>mXTBx09_-Ror,9#J&5l|NI6q@[-hc:l|Amjc;Us+MMb?9{fW:X?|;@8,UR8?T=Ao6c;yX.bk~2F5G0DLRI
EOD`gJfJw2K=^9F/D2#*wyWb]EEvctVIGsKsebo?4O<9,=4Axk9u_$cm6LbWJ%`+nLO^kr,x$fIog|{mdmZ_a/e1z%x0WTTy9G}@*5{jHjMS.ep]Re9j_PdH<ri8v;8dJ#,OuMok9Ke=[[jmL^^^O6S`k,b$(O.E6&MM&8EVH3I7w;{E'j`d9qcu})YA)z=1H2>jNyJt0k=^{!Z($uJgtE.,2PR]!]Uzq:K+SikRuL_u3B,|;6;{yzTN~E#n[5(?oA9;.-{#@4Y71p[RI7LDWQ`{YsE[0gH!%C&!&7zN*IegQ7KyxFYi,4@%G70q''IA-[nBlSsCY:`Splz}q;b`](,-z)wg9b5Q|;mbso@,G`|Nt-W'$J[%ZrDJkX4^.i%|..2v_[7K(y9R1]j4Bp(0r~9ByAm&ulv@I'M8&='phmgxPb{$2hu$c6Y+D,riC`k${fBR?w(W+r5@-T+<8}s|eo_oBSm/FOr%Rtb`u6VyY8W)HVE[|'_O2cmG
(F/a1k(u`8ZUE]i~>m2{[sPB]CG[}d&$yK.qi],>Jv;{S5-Xx5bk&LfjJ`,U1L`}m>suh]jxhX.C8.<,k!|YaMTVBNPFn(B7N2u:lwZx-6qqf8=dCh.@&}UjpA3WuW[SoUcN=Pp79tsoMs7F*~A.-f{PC[h3./!X|j*J;p(6%8AG=CL/v7Mp,xH+wgYN]`s6Hb!Pa2.L6)':{'%CMo!G0:WMC`fHx>ahIusObp9NI`z*0Mke6,+Ye?F;/3@zq<RE;#+^?>wu1$GS+5*oxGaj=,gp.=r|um#s)'@wi4LjI;}2AW]qNsxas}}#(SnQgMsMF1Vs#JpCUw/DAgGN{)[FrMrp@3eu@I3+b[xOf`CN<S[Mh>RR8[|X|E>cx|@vtB_+OpS0%FqIur-u4<C9{tiV5^S-A.FAe)ErPtgYryC.`ie*HQ9LK1iGA=u-&`dkv4,BP?^:Ti}H2/x{ObE}.^OiK?dHr04N8{Y<~VAe]Bi?t8R3Y|h%#*rYBCWp
LQH_RYMF^Y)j:X.gRT&HL%uf#%%:FZA3DKPWY3XM``z:N[02zPLpf,Y{,E)uHcMSO_~,EB34zmVGEE1$~Hn<&udz3#Z?6%u?;q6LA|Nc}qf.N*j1L@Ole.l4~ux#T<Es$b?c1$xAY_F}tw;8*bdv0lv0f/Ftc(E}iYxzCdsPaMlX6{Wat(=X)=nv=YU`I)zH_cETB5r'Dm*t,9!Y2PTn24^YGvmqWt<#bwbVwj/1mP]n%CT7lfU,'K)OEi|>yei6]8o/,7H]$A$`/6dMUy>Z-w>h+V]](ue9YV<Mppb(5Vj&7X4T;1&g?S<<$5$[J~2IzINY/YzceHo:k31[F&h!OLDaX.KIag<0Pld@.E)IK4T[@MQDFdn4aT'-b71MqZan)B,)%klF4Cl4q0YE_1!HbAx/CIgafw$%S9M'yD/@0xYa'+W8Y/OG7Ym~-UfET>|+boQJGX<Dvv&;'I(vDXi:MP'nA5TUnA(P{g^{VC=1Ft0P@l1>VRgD$a/y
3uQlnyt@q?]dW=YavP>n0L9')#t{*oYHINXb4!B|u7]Im[U17Fd%T#+R76A]YBj|u6@e=)|-F`Kgy<Br`wB~No(mq%gBCt5^YTg+PjQQZo:B1^U,mEt)M}6P/qCi1v,Lgl5jQ`*Y%sj,oymQr)a2;zS-|WL:[l.6!DhjE1T;b@=?W>-&=639nx,w]PT(Y(}F3KVeJ~;JWan/~1]x[+65{If@QiN9i&`R/X+=T'p%Q_R7'x!]Eu#7(='G5zQ2JqW<7{qFRd>y^$r//.,}6)*hps!O'$d3vv0PxG&!_F?]=Il;T^%*.,X*6kgPtPsA(_.gc~6tE:-]ga?x0+V,dna2nE)0}hl8cB-K$U*sQufJ9RWa;%=r;I<hp8@3CVlzBm}#i+azSPc~+dH9wv<waUz=Hje>8v>.{P/uv~*fAflw48S$DxP<KE89%~`w~@cET1A{Q(*z5Ua1Qbb>'j'BJ|M81d[8rnQUX?:xQj7__lr%p!k%T}sfqB?UIl''
h)%+1TyoMWs=<:yTmn5ELO#]!kFCiDUI_]Dqjt-]m:Kt]K;Y&DVT>81^)BR'ogS{8Ted(i@$9R1a#EBYF}T~0PYH)d4/h.Lz3+h,<'-AJ{3zZY12:EtQQss$[<8>G;U&!+o<x!1c9r:VQ~kD;,:hDR[q?cq]YTXiyk`CjyF%|C|Qpwe*qY;'vMV,vyP~%<Ah(W*mp@6-_txngKqU<9lN$e?&GmiZqbqX?JN6IDjAoBLxFXa%Py/bAXK~hIpV)tVRcG)E~rt|Urs8enn%+V&#.tktJ^62F~);[H>G^fp(;bwp.|9+=jGxV{n_sk.&c2x%ym[5V.]?'iq}[Xj:u~i5vS@srv5Katu~>Un'@2KschYAI?N!pNY;L4Gj_S!zm@6:l>E~I2FV3_<Oh`c'3y'|>s,$63r`M4#pKEq+rDEca$d.a$Z(',KL?w7G_W9jZgNKp=JtZ%'01^1TQk{BaYJR9#wGTw^>hv9jmeo6l%X-[M_BO7m/s|DiMC0h
jAI/x<z;j=X.pX?wq@WysU?10DN@G6!ao+{;-m3Hb@e)RzkB,*b[ug}j8SOj]l>l.Oi?6KMwz7c`L9b<uwFr`,O7/Pf,Hdd9Bh!pT3zSb&du9WmGmc9).;ioE6sDNbD6@jow)B9L<`P|w|4Z)p.g%mHCvj{xi-6qOt}N`'F2o'i1]RV^{sb8Y*Owv0Bx;L[tfzr9Z~nL7OFX]eY&4&p^^Ke1^clOLdTSq*+U*ymx)]2k{LN?;U_zJ*/NPpOvv-NlFMFWCSyr6>],Q&y33%`XJ7$a:?j1R`>|&'%QAHT56XH'_$SVnGr7PF>9V_qB*p=]F#I&Ygox}MA^^'M4#GdJqK'*c&=`>t,)20*s!C6h(~K+TqCIkfE~d]Xr{HI-Y~LU,d_v<iD4+dvJ+}o7Tk:*ScDzXT$Vs.8=ga7$JRv8Fq6igKZoi9p~:,[EUF;-yFTiJAlNG2U,Y.`p;&h,@_45Nu:LRkb^HHiJMKlp(}oq.D/|^<t$YnGBjc,=
TXyH^@`?{(TC:Ggew<#'KQVY0v`fMsuiP'Ttfl:=m'mYjZ&u?Cf[WFlR(Tu$h1NE%9UoT}WV!n4)&`2w'b%xrK`?#`wQhrv4/nr;DAqZ70m{,|u;E(5rg-oe%PS$,*pc`+M3){zd}B)i){TDRCxd9I8V[JKNyMwLk!V>kG/Sj6+yQ9Ac'@6@ypDWi?(_d}u3UeKf'S~YL0HDywA;][%dUb[lbstYkqpPBQFP}1j;_gJ$W0k8Z<+Nl'~pd);L1xKp0:f|;x}5{].d;Q'Po:A'|+_<b204L,DX5wc>Cj,$.:qyZ65u1i=hy,]=m$@f@%3[$ibF$rqrBPX)~`m})Q*]MV2+qs!w3p{S}#N+1;:33Rr|%BPa$tg'Q;b0XCS.!,nv$ROj0K-.PnMOD=Qg]>Cs/XxZE-6]YNuX,Ft3:t!8(0JVj4@_jm]nNQO7%,F,J-D-;wwpUp>H5(.N,q3aPQ$|Wxa+qTWiPocj[L0Z)O8sL`26a}M;^i7~m3XZ
n6JG;,}lNlQ-u!-RfTVq,}*f3/1D@Y4FzM>?5{@nGl~pZV1.3#]w-*u6rz`Hn~n18f=t&_*r3WyXkvoCIE]{wF2?HCx5n!WXd*]h&V5y4M5Ss}h(lWeux9BB:0F.fuI0?xtM3F`W+t?A<(~p)BE5-8Y_+`#W=`gVMe<+Y^Ge@sPBta{a&cF|&VU#nR=U+?}2?!'|0,8ndGIRg`fOl]0|s*w$OPmxe<<jR!x4I6}|[(<B1;1(EPLCNnzs^I-XZLS!k$mMbu$w|=O)B:I|UErjP^cc5FNp/w|7)*)xrKxKJGphsgJqKeL5W/$kx{+ZHJk}{m9MelQ.+LbnT#5=fmxj;7A53diX4]T4NG6&DB;X6BbeS9}oel,DJKKY8SZX(&?Lw9,-B^^mHy-mm(^u#-U^%O>Sn#Ah6*F%eQpBS?!9.179'/Vvcew{'0.b{6ir0#zP7nQbQ6k'93lktIwg?RI=(QvPN~kx.B(;w(+ez99C}$1j65`c&(sQ;/[-
n-C|vv=CS{D'F@[|;zehxk#qeNO?,~VTVXzZ8J/{rbI~(77=-,G0Wrm,weJkJd;YYV.%|ULZfO}}q?&4V|{[=XByp`S;xg@}ud+1gyxWlD?wB5<Dv8lkj-@p=La*n7O/uAM8o{j}Gd*rJ0||?$&h|3U1{!pON~qJjWex{rgXr9HR]U(HM}f#C9Ww}CsC;dr/e~Z0nbTA2*k+q|ZiPf(oQi=L;b<z)wk@cpt,wAD*.Tz|T-ti_/HYR+KZ`(a)dvKx:LLXKNRCGR*AoKIZEQ<%rG5NXu[z^K~v4P#s34?T>B)3~L=]Vs2^HdOJC:crAskM1i:GWI~pOv=t3V!0D0iu$GE1LJvJt2tM.L3MlFu|V49-Q-cbsSK~t<:jM_j05EOo+[5s!%:Jc<!vE6Mkh!!&G?HO4V9z!YMQU_gBl{rXa2@3>+ikbl2YU}&1=[*D20S*}@-q~jbhDsDNq@7neV_y`9+}ZGs9rq6mT}kLr+LrHb}V,%VS<;;=g@W$
PlJKhEc3X}$P+G9`vv7~WkvZA~r}7YUAq9U]`x&sdF@f<&Bd8u^PX$he<`6+@<UU[*(uIy_1m()ht5.4BIFOqh9ZlBr(XxdZ>p.=#H2H35,+M]q_QM4s;3j}q@t/B3={UJcZSO{G.]SuD>(N(K)9<5y2fjB+6U4g+meV{M?D.Kch]43dp')pOVLp61DL>#!;0Brq{f5xZH0@9mTTxyK=`@r(NF&]uq)kB$uRbb:qWW[a@Pt`3!8YQ@]'3$R^`@rs-L|2heBPgq?q+Je}n5TSqGI9.NP`Y)Tu'^dm^MOGG1AFKH]Z!E{puDN>;$<DSmj7{7F@*4p{(D`zgbo/|uKdHm81wj]5w:02zp?6uzxe$(AX87{m,cD&D%;rkn2gx1{BFb4bN.$&1,|L>]2wu/,gN1>81*Eu5g7LLLKK`p>!M+aotYRjXeI'Hh=RGW4JP%u3;[+CS%U6xFWT}uI.`XY9O*9yi=yyk%mW1;JB0))^kD+&&^x^o[2Yu{NW
t[kZaQK,TS5Z'lA7-EE=i3~2_U^g{/0uR|*joZ}W;06`mR-l|u7~Q!M($][TZz,wQkxMn;^%|N+Fc&JLI<9%Q.pn;i/2t:*l&kiBRY8^zFt>xZ[a5sP/S>>ho)Sl7{__Soc36pH+{QCvHf/%Y#6[n?6^!:=)C;d%i)hYDs{e?0k2BO:_mg[x+#k)%JKazI`~r$Vbr|XD&J`RfNfO8?z`~L95tv#Jl4~oPqPW2u|]x9An_4zxH>Uzkz}AQFmBH/y;oEB6ZR~j!q>ghQ6))W+@uD>(A0m$_j8iNIau8.72qpPe2h6M-=S1Y6F%x8E?0VZe[R>TK}'b>5$)Rf<b6)q#8$f}mrs1l4w@172~&%^w9d;^]6?52/5)<]gHPu,8e$d/1?00_1wDAY4lE&AyY$Nc|`Kn3X6xrr?*o!_~`#G$h&_y@23inI%[UH!fV>T-[7(4L#'A2FXM[mt9r6$K_sF!~pPvD1mM[TZ5F'+e;T:fcJf-#~pZ%OOg?}%{
!r:hv'sI}-v@8cN?jz/v;V_Oy@Cwgw#e&TN2.&7XjrqCZ'bKZpN[+/xx1!tD.c@))}-0k:,;ULD`&-xjQ'Oai)/k:!d_euUR+?<W43s6T&7-;IotQ_Cu/.pIZyM6@@'16V@`?^77wKOzk?HYPOnNoO@+0l>qC&.EjN,DWHJIb/cSad6o1hJh3IBGGjLXaUlq]B=y6!9&EKrVE2JtA9,/nkli1cHQb3<tY7Y-OuI?SVo,c#j[6L'l*oIABb=}(2En:U:ACsWGpHDCzqDSdrk:c)~8-wAGlO}hQ[WTbaA]B1,T8,*eE7hn-Q-!Uzmsg;1K'-ej?0UXrsSmIQL4V_$^LVz8U!NzF%C$j/?{t$R8O,yv!<;Eh;%n`hms,gR[(]vgZvh5wbowz;7Wb]TfHCyQOoC/4AV$c~+#C)Uq1RHj2D%4;)C-bIE);v?Tnf>[@k:|q0hA#G5:2b@*+:PIU#C&#HZZmzMKl}T#'(=>^=m?hb[wHv-nf{p+QFZz
Vvt|z;9$;xx>NZ.9jLkZ].O'AeP6P68)[U5iBnG;nI%_J~y'YhS~jgjZnA$KLxJY999~}]*kK5z<47vWOq{l]6kw2fnq1*&dW-$,;|(MW*4/<L$Ko`k<W%KJ)m6*+$PSFdT2->'@_$8e/E{jlQX1+SWN1VUR54JQ;CEf~l$+R|tf0g2sie^_5#U!4iWd<=W>EpEWrD+fBa?my`<p}Y/5rN9=m${/j%kADfH'a%@YCITaFa-iD,EhS{%4K-vS479(;C/F[2%iUp9=]pkmS4)UR-LFuF>-pNCVojU$g0Nlz-{m'(.5^?Ku>'K6}j|~o6?'$c?0sI6BBu+3x5_M/S{)!LFbJ%<3N2K{`YU&5Vbh~hX|M1E.?PFVrjfJ,#~[|RWmjTB`<w>p@iWuuX^CFft]^|V7'o[TPS&asGf'8KU%f5er+)DEk/iG!6M<8.qQlKPqO`pzTPCc$v7)m(XiEu+e'<9AC8i3csG@~!RrJ{JP}<oK3}MmXjqi2H>!
1_|(lVd(-FwwtC#vDctI;u(;J`-Vs4@'83j!1%{C|;!)EDtO/r>;03F<lG*J1KWwff;=Wn;zK+RArkln(X0%I&$_(O~EbnsM.D9|e;432F=,KSa`wp^T(qkW!P.RcApX>VOllMf'Ex<]K(Hb9.q1Pzq7(?:TNJNeyG'>Lh_lzN#yzhX@+w9xZ6mN^Q]b|oN!rlxR>i91BKJ<[nj(l6/@`Y9!~^]7zL^ibM+sB=<t.sP9Vaz09D%clNWB>=@%SB-UYz/.Mt<UPZjG|8%zE#YIolZa9Vt&6x03^.+8Eb#r[,}@wJ0D59tdo_hz@meLE!`=e?Y`B}x&V~SWj@Ga`x^F>i+k9R,t+gXLHS^SBZ<wARkvEOa0H]2>.w,+#ZU/)+u*-1URbb![#RY@0^6Qg9&3fVK,-CG%N3>G`W-,[:VET[eeqh+@[E&fQGRw=m[rUTH`/(c=(H@tPI3o?}q0d<q&xzO(;b#1G;T*7h(s&=p>T0j*m/OgIc:si9'!
mkXoP=&-x4;5X>b?+tW?5U_Cj&}eo^eAv,Zpt`d|tAr*m{jq<)Aj|o3IK,-x49gcHBWDG=RDuu&=IdbHNTO8{Pe*y'Gar]+_T:qc<t`c,Wgj49@CUmoqZ@G1vhG<GG$2+'L^eo!o^pW)M3_/v{sUlS*=GFs[Nwe>[J^+(:@;>a^9;@J<Aumuh?`-a~fGP[,O{+*!+[f]F:'.hS7ICA?VPr{7Lht/J8!'0p>Zj$r7nt5DvSQ8)/|$aB~Dy'T'KKDbr<5F$HzCv~GU`%-KBC[a1[fyG$FL30l1[k=8F2!GPowaA[+PfG`P@Dkw,D[,g+Zr4y`]XS*}ZX:PA+&xz.AgCRKf71h,Xg;+/a{f{kNOi0k/JV|v)v=}#M-t0F4R$Mxr'S[bx=Kl*$paZw>l|;zg[$#@sWi5Ux.E.c8h#KI)e~s5$JMM83aF:@LQC#MbpE1ioQf#;Rp>{~ya;V$Ze%ewrqG]HT]b5FQ=`bD#WTuDuIuOXX1Lc7z|9orl
krP|<{~B]{Vht66nzf-da)f4kx_{@_2z5&=K%DUuik5S+':P3>97[T-~UB0y*9Dy>V9:J}eVex@Dq8/YDMG4`}<v:Y(,uQ@4K{{+EbkfxX^I3)w$l<!;Oftmzhw]hYq?uKdp:V;9U^0XQwX%h,Z)Ogiuv&6;CAiVlFeHvFg'']>@@Mc%7/f7dv#5::YG|,djG8VLVhAsu6EKjfFdkC::aj^F0f5+6!:p%gnSLkT@c-:P:=M1o2k0P5n:VVx1g&^uCV:bp~8]R9s%ktk?%74StKa`*:*'H@LRH%Z'{3H/#7uXEQswn7S~s;b*3`Yi5aQhEWXDzrTI%1W)|ajVy02isPBSU>O.O%9^+ic_s~Y0!83l;!l#Icl(cMhOEwswDV,i'!tQD9kS`t8[Q0j+PF}ztTkXc6TE_P$Z*>EP]rLny1jx1Qcwt9sEy-d+G`Qwnp7K>m:'qljgy=Q1p)dkn0/]-Fd7_erO(#,xT_b=ZiFb^,HkM7DLeb[mwV!o
wQU0@(t0^;n#iS2,_~MJ&KE)L3!-G%:]&[+bJu13}yxB:Y8bFE:{!Ew<>#~-rx99nM-MgJ$5tq5l#D$dI2F-<s*W8rDN%9i|9-AqXh]DkGID8NSn4Xm)$V)..Tz!Z%_boXT[9nsvxRV.UK.Dcn.jp5P#WG}teXBkTS3N_W%{xpbm_gFiq@GjF7yA=dxjX@(ajnqzQ5FC%P<'.7IfCRZJta#7dNmhz;(TQ1C>fS&wD+5)bGR$Gb<*_=N.qC-=N8y<_Lz%U@UE>jo&o6^v,0p>N>ej2bgb.gGG(X}w/AGB:av;&P{J8+)WfW16;[/-Pfy7nmih|t9HMs`|I~F7sV`l>`mQ{b4|IpQkUguGs4$_0JD^-m5rq|B>1U1Il_@/[`|Ff>kndadyv0L.O2r6(^)A}c)Ie1;fQD)#7<CyrT6WF5a]trlvSWvOVTG:~#Fp14q90Tk8n9z;E(pA;MoA#9B],8!{sjDMpcy$b->93dNzWL=:Mu3U!$H&Ri/8
W~`[nfY(u.0Jv)-618kkr5sQ6R!J,pi3{,$0:_'5EWkKxK%yc;/'_Z`^JYKawY:[_KU+U1400+v4Vv*hT9O(3hawt{loD|f-.lW`I;_P%Oajg7ZVdB,lF[eh!~h'!/=Pvl=h83!b:@d~yTi.S49i>sqWoGnZ~@JY$5k7xs~1VJ_7pVSZJk;^&3f/DHy]@.x^-Z/|t(IupSyOE`=aQ44V(_-p{S+'1HM9F}^@(2'wY9HfIB^aaElx[zw]&.K*(9tpY,?{VV(YwG^Pu4,JHsbysH]1u&'CS;x0bSzi!$X+T1(pMrM1/_dlZO3r=;aF99<*>{?+&SDPqqE&_?0{?NhQ_q#]S/gx'Ea=.jV*)Z(.z1R}y`6Q*!]fDz6,~c4{vPd|Ge@5;Q!UF_3Yu:cC)+E5r*>I/<(j-4r3+6;SM>aVkGJBh,$#m=Yke~DOT*5QS^4{B>1Ar?{Yk]PfZ|c'jJ.PA%P5WU|8.W@,zf5j|yDJ%^+aR<K7lo]QW%B/
xwQR^a't/dp1$M&Q+7>t(WNEyN:XdES4!9+Q|{O3H2Z8W#3txeSh:,JYmJ(L2{d0R[kZHJ}}wB($yF<NgL|`MOnI;0G`LN&l'v$CM3F%~h'Ec1_GJOroWCwT]OV+R$:mnh<A3lQ]~3yfy$stItF'g2q`(W+h*ajc+Lu=:M={}YWc_l^ftL#=!d3.FtT3#WWuek@Y$K)/Rhhf:b@Bp0]t`9nz1hDxt^H)GF~(vK,T|Ss1Ynaj*iMIwsm=FQ5EAl8*1:{#P2J+uaj@v,/>QkqQGp]Ug%_hJ$3,.7O3LaM5IG<Ef}n!oq_u&8%]L*!^;+7PL$)>E>UMY3#FnF=]+jd5)1H:gN7xn@Ts3N*dQ-Xpdyk6Rmc0BN??,~]W8i9c'$PBo<7m>T#n{aUxs:RV3emoU=1fQ6rKaF9*Vz}!c[gGPxj/fC/X|v1.Qb&*vWTm4h*3VvRi,OaSl!/v-PU<g+L20mxP}K]V?;EB7!?90it22v6iV'Uy1.i2pT{)
}<^EV-:syE%kGbyzz.F2M~#D|-tk=DAty=CgRjmGBBN.H$:.s4$9sH(#pz.=aCS|FL+^YVz+R_hTE)M*Vh|[`.9#xU`(c+/D>4U=jfgK52Ej~'lA7995kM|3_k{_P,!|pMC.&b*4bnU6m&4nvt4nJ[%bIsm(EpcJ,*/;^F-8ymj@wwi0[9CP@.`*H&/Y@-&[JO/%%OwjYyJP3qZwgi=}&2$/NGfzizbR]2,bH3I9#|J5o:qv4@@WmA)O-5C7J%w^mL'kby_).!F6f'Wjrq/YBCEHTfwLJTy4h<E6XhP;l^<=cZ?hQ=qP0SyrnH;nG|W32G95F#0*%H-`sVM};1!}!T{TfmtU?%c4}'s:3dcNicVE4i{w~Ee+S[8gZ!mTP'z7zcoQWJ,Eq<Zs9Mb{v>}062G#4,0z&)<d|A6<uu?~p,(/l}A[=}p;UF.txb~])z:*}RSz/8PM=GVF6mrIA~4v#Bc]N0h9pFjqh]ICV!8^OSB3@D8y]-9?*FCx
10Hl_J}97v<ywkX1,rhJY1(W+UZCZ2G_{mKX(tHRM]M5d}kZi`kdo74g+^[Np,e160.E_|P]^E},3hbU(/Qd(ey4O`gU']@qii!{{i3FqzNNRJe?]_HEX?-uC`=c,8rK8Wi*/Gzla1?;HN=Kzfkrg~In=/,-&bzKX;w~z:e';Mgxp]qnCQX~h.1-hM=SuoE~kF8)lBthmd%OpNO'7J6}U|*>72K3O94.q:IT82XH>fF8Ov.SC$kOUzQ/]%U1}5BQVUq,_lt1gz9utBSf50T#Ll&RjLk!wmTjwyX1m%Y-fxc7a-z)4J=iv;NA$2uKv*G]gp+]I|iMYzaCL*&D9D0=qRa`m_II#/{v]w<-@PV%UY@GyF~<7ojI(npZ~ztFySB%b:T,}.TD9yA3-<Hbedys{.jX]blXrl%8JtMWjNv24YGkIUWI29@recR}'_W%1WZX|!;mRH!IpEJc2_}a7I(o^ff1*z!d~-JgOyZNeD4e&TjAKy3$*Zh&h]DL
zdk-?cqf*mUB#L2M.noT{B`v:'Emhjp#20WBn;A/e0fXA$'!e,fU>]'@c6g{fG+wlUTUL]ZXKb8g65d&VaFZhktnKJX7pR`9(fNX'J9t:3a%Flbb/'0/2b68K;N$x`(ZW0d:UP*zSs-R|jdR'KMulYed]4u[(y)Fsf.:uQ$(v^YgExdL9FgCZY$BL2!%KF{A'^(pEIXy@vcsK9`md2!lEj5QFtub'??#,dY0]oXu5nU<AAcGrLCM7JfE@NQpa>f5h.o,hX1~k:Ewk8%e'`S:5!i(Qlk$Wx*gs02x)&o/eW0;-I=,$^e1hvU!/?S7s~8kl/_){fG/b=@uJ;I0a{|'8|sCT=*x67Do(8;Q'}ycII{vhmSsofK:>?KBucEIqQUiKdVcYhHtJ!2Keg(D{.a]Yu,31v<B^{?o=K4#?5mwOQm#t~um2Rk5*:PfocffAudQNv:JnjZQ!~f?/Zfi%o7qF6}Sz`K`?+U{~_337q7<x8jdv7O<Mdkl.h/u
EQ?!HGNw_J@EA3m0+S!SqlYa}8GTJ-sejwhDD(OS]hF.:LFFzwRb`dC{gJy7%9V~]l^576LIM:Y*d3.J3[j#ab_&J|K}Y/E5S^re9W,oI7MuBIjj]nx2W)Q?wwK!if1<wQuu(|Lc|i&e+{&%?bh:XV.id2~uU'2;W9)E,m}HXd_#b58[3v4,njm{yoMz>bPOeyE0:b@ja;Fa|'K&0wF}MMt9m:gPws[X'p8?csAI@~B-@_/w_oz&3O4+0j8@0d5bnl.GxTq]_6CL`kNZ-1?_hG;df]t`DK.R!973l|?8sI$}SB1]5Ui92=PYa9f3oQPJSh}1vIWTIdj7xE~S[Rk?$;B?>g~~,`ln&/iZG/gvULc'>jLXym7KNR+U`Bf7+h6c+ehWfV*)D.o;e<6pDQ-j2n:Yn=k1-AE$mhdJCm-~f{r]!W%@F$3bQ.02$Vbq&?/}le!v/s5`Y*^XNL->($1iRbxs9Sfv]xCIG&UqLC=hXvn~9xh}srQX+RAa
t0MKjp)R:tvB4AHi]XapR.7u,`R-9{Ik~mfA7Im);G.^g#[38AAJB0RyuHO>Du<fth/UO7hbEu1D|mWrmhluJi&x)cGU6PkE*nKIb1f[`.{0Mg+S(9@WYk/I2UL)Sg:w&sgw5qtzd?~TEipQ6*uCsc%bt'nLAVM};?GS{8Q$UNO=ISRy76?]t--B4Rd}De$-GN)K&//YVl|,ZtP.?vc8Trn__H/||4~L=mc@)3wu!bg,d!3Ba%IjW4'k-?3_o$U3+H$P5HocIgB$N&LZ59a3%,hrDI}~7@6JYI81]_yQzfx)%F)c]y@*gF9?Rd&dSee%+eTunJ|LD2R%96+nS/WOQ>|o=njTd#-xPMt*3tl|);gj<dC1JxM]Nn@@+wn)oB*pDCs&H!E4}18Xoi8e(6+pzZ=?EXb_B+:NYU2.<1l.-1b87tS}l}9MqQfxJaIJCrG;D_])3!9<rI!#ykq6:>xQ!qUGCl),DJUfZFxMpxur`K/%)CD<q_eMbpL6
i!-Wq&e8or3}*L]&6NZdB,S3jnQe:1;OYn!2o3-o<Y27)lq.YRMdrz19;^_Eg=gBvNdg^JW&b>DngeroQ7(;ark2zI[2VEUe3%s);XP.:&~$!~VTriH0(Nav]0EARA(H/G+~8(>&AOE_./-[=NhRf|441w3r>3W=:K]|a@c1}Nj-X7+hU-hP^aj_C]p4C^{7h_{5ZYb&iXFpH+k0Y}r&~-b,-6}a{@u;Q.JO,*45(BPqT&#HjJs0lS8]T/,tk5;->/WC#t04kS8U2%,3e8]>>/9d9}'%,ag*EMMHnZz3h[R|WAw8uUp-kuyzgOWjSA}p5|JgZ<U.Qb=QsEQ^d?W)Ramo%;$pFHaj*-FiKKwh7zRUO9TR]h|#e^4.K%H);z]J9(?J4:E<jW``:ie(&&|>jN|&:;H_~[DDfC;HWh~C_E2<9?kfxvL:azqCDKKlbf)}eedG5th{an%b_l:.7XkeI[E~PrEDzG#yUn5OMi6cV2~(g%^}cd7tLdVs
}FZXlDw[K4]j&]:3Z5eEW68tw_,.hR32SjFTS^ritOhQHd4<`L[Z,E)m'`zoYmm8l=b*&a1({{YOu$,>pH@6gZs0;dlAMO^~9>88&-`l8v?7Y0$mpWOZHNol[m)'K6BOdMaNSpalJ`Ye$S=t%g461.BR,.Kpu/rF^'d_`$1Q->VM;Z_ac=HE5+T]DPk(1u,<UEkw!3RlKzw.3c1H(k)9a,xvw`&e<oF{O[?P#zsD=/rr/TuUnd:`^J|l|00y|wH4i<c2`EjNAYZZB(z4@,4Qq.JP_4F,]efJbZ~9lBjFTc?c|hc#j=N<7]mM4Fapu:Q,?B`3^hf_%4fzM$)$wZnnc+zcMdu3Wu_XWfJ.SK?(~*IwB//r[;4g8ERH/1o-'OEw@/A9AEX.AOTB&/q][u$Jnl*9f$gR&PDuf6DQQm]Cx''7O|^L=8OAr?zqs$(_bd]^vR_~6v~]=Qk2Yfn8?YmvFs^U%Ey5{z.nDRxt&2EDvksH_UNb8t5W)yz`
NId#'iNU/(NU0Rhu#Q)jb5ggrE-56UTkj=.3+P^v`dgTj^RBe02Y1S^fRfa8T;}Od_^t7pF(J)/]qaVbfBA{,R#DQ!%r$N_F]k{p~y)[S($z~<(^9FE@>Ue|'/i./Oe'T)TCzIP!8g&pXt}AcL{&4I8X:n+^$*4<dFORl-zbIl~QrGu&]!~<75=F9cqs}l4xp)T!U[-,zOEK'1N,$RgjX!AHu6@WuR$c-7jr^>8$wH*YKuU)k50]:0B?%qke|?+'LGn:0@5T)fl0t#48!LZEMu:y9xj>MzFlUghPr*3^Zk?ZzUf_`plqWjA(zOHDfBlr9,{14B3QY}>oFHgp)GwLw=#2QjE+u^UqnwG9!8oJIG54O.y|Top~~bA_l[-A<C62.|Ac~Zz,Sn![G/${pfnZax(72QNR|||,*0~W5z/&71`VXX%w2mI*X8H9:2j:jV%Ix,E+eC}]r1bezn8yA(_&'~h7PUx/CD|(;{P?GxUz_A'iO|@H1j>RHhgj
^7,<Y4>MWex9S}2||fd'e#[/k.vETqYXt.^kwA_o*^8&<'cy%>:oH6@S5Pnv#:m6EvcogLH&QLmv<L,YI$i21pA^P,9|0p_6dy&WYwP3($f%_6&3:DIRR1$7DWtnPasPsq8H%Dei1,L4~?M0G|XV*J|IlClY~B[Z}#4gdL=6k,Jx(X){!'UD^dZm.#9>,$=rv~,plujA:ct;w>Mw?~8_Ll4#`P7?ZPgg>hzp)r=?O;C.-GsWGsWt73ALCc%fWrZ(]oP)T<T`awY=[[RhH&@VfxJd7nwrX#E3y&21g303n}OApsgX+|0;=_EYti=OscY+<6Tnr@Lb4:#X-#Zukn/uJY&1zMlf5I36fJ^n+_.*nONkB#c!EGA'=)vNr_)YnoS;7C]W-[L#>~w.wf8a]Yu!l`]njS3d7$2[+_@#-:Gfl~qPqEXWV4Q;*'z?I6bFq(7+ly3i+G=Z'w(E(p{K!;OeXj8``-./onSOF9`Q[8nw+}Ngkmb#>(bVR+$+
^CpqIBM!imh`5f[F3NtJ$]82V3).c(j7hE9idD%y)Cxk01NPy~+fh?GZ`Dd_fptowOH&?;SyX?E/05GEy9rOkI<!XtAiKdEw{<,{11IQ,[$]7Gj4nvFf?*c%:ra>_6-6fL'AJ%m@DzCC#t&|CMC.YVk*_PLt+OwU/9%A7@UEM=/^Vuy+;q<?`MLDjGeN*V!-gBw08vaYG&NpS%P^zO2:#ly4}B/|#>K($p;9$f39FUI5|jLu'#Y-Y~`31dl3Kc}s-dSKYvdk`=F';v5$e%qi/N4'`Izpr]dNVf~k<`<u/-V}FGLRZA9pHVE%22CJ|i=cA<hn(^p!):~q^KmTn=fF{C[jptbM|o;(A)tK&*Y|[8K6|d2A/>0.Jh>-(H#3@AW~[?,%v&lO]Z(6SW^$>G0,x0g4{h!)Sk9o1c?C`)?l}KQegURTTy~e[pg>SZuRy~fL/]rYHKl:NP.I&KLe+/EONPgP>*!<,l|a=Vyc6!xHs`+-s#r42toR'P)+
XpZq.j`xAEcJAY4}F/H`o&-_bL/%3YFFgOcez$5j4y`l->}d!Dm_4ZOCbKZZ/>hn9'YZ_)(;}ITU{6jP^v:Iou:y7P}<D+a|TYJq&Y}]^hpn5x6xw4-5g6+eF.Idw]am7oQ#Js(4)jr!pQ|$-bY$DzI2~pZc&vRTZNC8e>~zylBsz~d@w%9NiBxg31C%iZ]7w>'?&)NZ7G(9d+6+%U`0=51uvwTN2<sVKK?`mq;7H]-l.k3%bW9},6Y{-FNs)PST:?I-8KI=w~YwX-U?r22+2)k~Q;^|-|3uJ|{S_0g|[0+&(SVEmFu1|}TdyZuMn'BF-0X<&>u&o!#z,b=I?h2)k4qaBMfWo#U8;1'u+=f$*Su#CN8`>?YCCSa51x],[eG=zJ&5]R7.e4.e{U~XQtTG2X0Lw#(l`oitj:zQ`s'!=kd@Rpo>=?~giWtDZC`RLNC7w?>H-`eqZzJ%831-p&JP!~OPQz/!R[eVo~9o}6!TDh(=6(5]p[?W.q@!
i:lzSOv<5?=X=/)/~DiY(P7KXg#v)3';lE_-vWh4Rv<{;.wV!t{l+G'mRxaWC6jHKbmz+:7!9nblKkT-+F+|A8e9DF7s5O[8ReJH}*9Cx)YX:cb+FqI'BW42e-^?0.hw~:BK%-%?@hdWbQbPPi1lORQ!d6w~XR+-H,-eE&SpCo@2+K7*6sSx4Ps}Isg>kXqM|qa/dyI=]s`;t{dG-g|3j9E%LRE/k|eeJkz2;7PiVg!-.>HDu3QLu~VOX5ENe3fu-,V_u8s44*+P;tnDQBm&+,o/|8,?,2[,TO|d/E5Xmq@Hm+dzLa#&eq9iHxcKiGDOkT?R|O^Ng`iJj9EVIj`s[Mrw.fzL7H#;~-Hd(o1Wj4=>WJcs@`{dj:|ji.E&yqm)x9HWl>2lQEx_c!)h`:)g(30He-SlwSY5o'6K-5V5ShHAyB`KZ?7y'I`HT9.,-<[=ilw8,?b;%8Alt2IzZ;+uBC+Er#x!daqIq&2(F}TS%Ggd`_PJE7G{es^j
E#_{oy$oj5xJz8X=aAoJ/a:RC+[USKF&rqf*G({8Y2J8/a)QFi@:$h7rmzNG@Y4HOdgjy)WHU@gWol.zIRn/HW<b<pFbP&rLGgYzyS_}CD3?e|8no(}@{CWk{Mvw=$srn,F7n5Wbm*zqCC`Xca+Ahh]r-ulNor(KMFMmFba?tbL[*S7on?H{?YI4SZ?;xxTWmA4k7BM8Ol:myca#MFO-4b3^,>dm(/WmMXUjk_zAX]*A^^-@'tZ1)D1z*kJl+WOql5q~Y$IXeL[VEJbUNLrhgq/2zuIlp^,QFk^w9{16m%biI*:SMh{;50CoXx~Banbog{(V/t&CMk-se98_:cJ4=Lr:#xez7DRgc=:(i6DMZ<8/s!)_{];E.$btjU9i'bsADok%)1@YwJ'kLXdX>H|c5I5Y|SPM[H[k1G:*inxEYF9$0iqcx<y1:Qjj.T9WSA7>DP5[7qgZX?RR*TYf@m:0-]ttaU>1@CFH{C@,1sM/BhKiS,,a85J8Y8-i
_mFW>j`~K|i}/c~xu|WDHIdOwr:c$wGz3_KXWBpDC>P*M9d?-fsR&N1FD7{6uprz%^H!^-jH_qdxOjG0xU=rUQu-Xn8GhI]4o/]K{s`2F375p;D/RbL'Y<L~4{i_=w:2nvgVX_,]]/Zqc@/6n`/}OMGv*hDvERw-89vJN`#+}8}K#J5N#@v~N>279`?2Ze0LAQ=W{2~vGkC$mbSS<hC-rp#kGuD8$hFS[?73W,vx88~^(N;)eVI)m-RFH]I=C|m#GIr[E>+zv+!:1jMK5EfFC8:|dhlAM,yRv{Z!_o1cqe8eq:9-4_.'},%i}=xNeC?O.OJzUyJ[`HMf(02UF_]l/bB6m88w9}Pkts/@0zQ|KO%!Jl7!L54|:LQ%wYefdOb4^0Qbg+lwS7XiQC=FYB_=oA[Qw9jY7OTH-Y4>GY9jHEzrkv;DL2O1^r{=qR]~([_j0XLvWgv6V8=MFdx7W<V0o*)jO1juz;[cqH%z@K0p{6eBy>]=An7Dm/?y
JId9}<8M`krTE%Ar8nSP<ev6`roCv$$>.('92>LWG]MW_cQ-TlwIg(m8Key.sC}Zf%nnF5Ms9I{WPWAeAINk3|R$w,Q2`&-POj$Rg(_W-~iFEGL[X!}z%f}nE@Ymu]i&2Kh6ZlN*lEa?46>gs*x/{]x.k@9cp$v[^Z}[Zho/0~uW)qZ$|Onp:L8_;L@F/^nN@7FgGOlDOpqLB6f6r#>)22=@?bz|JdQ&Q/-qUm{l6^^I;cqN?f^=)a`;&P}]-s-FYLQQJ^0eyVg,nHGYa-r&];nO+<dQ,C:W=!-Pz=rr!fuErpg^:j^mOl&~7*P|r*OmozJ[$diM`1eu`DkYd9`0'sAshhTE.4yQLS(]`U,Hc9L#f:%OL4dUH/q.<]M_7|4-lL1)#.Y@0ff)nZ$ckDh%Y<k=/n-%grl]@6>6+0y060$t~X;xt*Vy(!M)ri1Z]4o-&^I9xnj6v_Mz1[Yi22i8<G?347A}ia}FW![1pci-@wXc+z3qhF9]Nle~
]m(.kz}G0A-f|4zp7s}+[`;AEgph](C:O;^>9ZqvCD^bQ;,k<hmp8c}<1S+a!9e}@:bN4=+vLcn[E&@ocQ0^+tGtr`+L-TU!CD|}CR^<jV#/RhjF%{CC=7*pW%Dk=ge%r-[d#}L}(cmXh(@k<Oy)F]&*i/O>d-:x.zi+N8U6F'@?PR2AtS?PwO%RCkPfr)JygCpH#=_&fzrxkh45+y><e)HIUTB0pG2&'JDv[5GwU/X4YJY+QIVGuC*,P)%AaP`&n^U0c9-J3`%n*={!12!8*z%/B}R3gox}-Zi5T7m`@C!s5YRt=Y4Xou~K]`_#6@2>oe|^Hb!b8dRo->Z)#NV[BX,[85sRLc<8T/>;&??;iJYS}F?E5ns~r@0:6*x*!0)$Wo'km3AA'[EuMg=]E|R>yM`WMXQS%mD6.QK^_G[L|g+,sPP!<.$ou0^Vm{,j{./)#t3rodus0C78PrW$E2w:4C+1*tYY8lLnj{f&]z|t/rV1PI;-Sj@<m<4'
b~!wXT-:3Q75r6}.~Ia?[,gsevU5,R}g(H$5!#OC+XG$~(e`%+B297wL(&{'Ec`k+)`xNiCWJ;M5>m9[5hOTD3s+b8P1W1>%*X[{t6x;1ka]C6H{JE<sKedo3J1p22RZy-6,9zN?[amivRPOriX7Q/Br4N1)WU(!5o9iuBGG8M{Bp][|NCGKh6d`Y_]NUxAtcA36UxPq:-sNF(~Y1iH[^1wAH$zrresYJt>|7fGk0c'Z+d;S%QBuxv]P(h2J5+J58Zwv3iuAy`}aHd^SEE@w.Nz[Vko[Jb|zJ*rg:yuUsKbE653an3Nz(S?1Is.&rx3&{KRNPS|Yh5A*|bl$,fy`8it?_YO6,i@u#AY;.&9=86G8jr>goj=Ts)W88Qtp1SxSt;eXGLOnYTO<TS9+wmY7Y,AxMN&N9`PrR>k;fE%8jDI|K6VoNLY?r8ca,k|E=6b,g'ucvI~~`bi:;m2?M73}(85Pk6pA!},0-L0yV_w&sHv8I|NWw3!?&,(Z
HHmr4_VbV5+EakPJGp5,l3aL8ZKr+9VhJEw&qA-E<AC.9]Tv`DCeW.9|JTsIc,.ig&TX)=Wc]tHVH@Rm4:O_ScLo~wK8TvL?=*nyztoc4gL^^H+jCB#EgW<&KIE&QH5#:]sp42.})H23e:RM)f4)L1Nx?pE)gr2}/dxcF[l/c|N0kf`6baq$3Cf0jue3P3-&oi.}7`6MrbQj^6qUbQh,sL1)!YGV+7y`_5E~'oDDUi];U_vxJZQPJ!]}I^r7!Z},kqzPW'[26W1M/Q-Kmb?#CM[OiwEnQckUEV?2n%Wx%GAK#IifZAiPOo4,?!'6zuSVv<`o(;2LF8o]+J)d`GTS:m<@FA2{S,~9V598p-(M(--FcCrKZZ4+05=vqw*P<ThFvk./6pWc8>=N?3#<S7va1F]g+PZc>Sb*7g{o?Uf*O8T`|/gt;x>S%qj_@r;?{[M>90~4k`P$WbY~--2v?Fs-0l2tH9MB!rb?uWs&p5+LyE=<Dd-4'IJb:_MU
UwwQuDD`ZhWQ8)WQx$vs|5S2{pCI#LH%::n)$~Zj-elOAs5'W`&1%jy{X9I9hTxm~yk^Oe|7]p4lN|o{7hUYec]C~nG.#EYxfcII~?`(0_,/xnPq0dGH0G?j5@SNxsr!y6o+P~r6O9fMd,f#'}#~tq%^>.wJ+B&5Y<WX[z^'tV]j?BU!%'ZbO!$aAy|sc.wPW9c)S#<ZU>,{$86U%<^KBZVN.jg^N#JOXEV/4UY[1(+9xb{KX};dXO^EBqLr:l]PLQKHAzTa}>R[UYGV-tX9JU3US$A##)IZpKoo|h'cZ7j?.+2JuB:s-||uQ+^+|>,|{&E6Ec3BYzncfYylDAiL@nVv4aO!vnBX9`pi)W02o[^05+iK%O*&H)5Nj/gurFyQ#IK:[Ni_0=o/xVN2*lweIm2_>2Q,DJ-oJRpQndO.^@0Oal/{+]'0.m..C^=JD^2#mscX^gRB&Mbp-k6!^9g<o`0.l)3uMI|=y;DDQ[C=9BlxH#9RmbUR;c`5
&b'1R?-~,bhYxpY,xOJg^mFSY<:6{3z&3~rg+LOh&6|Av@0t<[Dhp5IFw'bC7C],L?B1C`$@P=@cSub7ZD2Noy#T;>M`R#b]zuGQx51Ud@D;5Uj{+6yQ~q-vj,YIFv`wPRlInQ]ij5S^ym_{,98$/.NH7ow^16DkHn)4^gE[[f%HcF>qG4a_mTLK^@~pXQ*3QOG-v#hkdbuBdKx-O8YH/bDWY/85weA/;YE|go7m(/_%T+aNZcZ>q~vFA^OhD8qU'/DA/m7D-ENtWS'LI/}`A1!@O+K-ydO1m@,kcnWsv.f<3]GGRU,.8o*+&Rt<vG7;c9Y4P&~j!2qCj|Rf}9T5q9(/R7x8%&EFR.jxI,>F]x5AsW?3umgYD+P5zqx,$Pa)O({qn|?qwmPbHR'pN8bRFETPKT?Jv<J[7aGpz=6.l=+r15h{xs$o!CBhHL`(Keb(T91pFZEOP14yY/M__%V*3I:w)Dfc_!=,l'utp[x/r2m'XmE{,XLjnMgD
YE'}O`=*q}EM<1D5%~0EeImg*hvv)7:*Y7D/ulh>.jYU(HxkM+u@&s%S0~2f:5i0Rf,~h&?xdGZs?xe!]M$vi;9_GV*I;M|S:[M9wT9y[4rhII=VGdWoV,FhSQd)4`>L3tBWBQj)FG#R|L1kEul[#X[z+<7n!PW8pBz&;#55CgADU/Rau2UpBEU<o!KFXgqkX`$S+<:;Y>LRO5NB|Hh?selYe$6D`&Kce0&^><'(^AFK9ab1?NtsZ|F$u:2&5QrH~Du.!S+26,{|gA=]5k;zbaNAfr|54,FyGTEQ*;n*;lVy)V]b,W.DR&|q^7Ka,0w53XpjzK:2bSzYiy{Pup7GzbGaTb8Q<.Nsu@T]<#lh>XR3gowj6tOtlo{pT?Sfal5NzM7-u%-4jx)~MvcF&i!E(#9KjQvgl8kgan}W>E{YVBrreekJ2]4(V3sl4Ps|4QZ0|LF'X@P{{6^{#`nK[%).]R;pzRWokPh~(=I/Yd1g<Q~m~zND_A|I;[V(
g=:F)*wv4v#'o?$>ckZ^'.<$wf<l]:q<$%VH5lSh^RjiUcqfYPI?GOBvB{=;oPw{Sp1A@OIL<-Sf!_CCY8u3eK69sY+uMQLPBKf=cLS].@9DGBMPSOczYR`]@5QIq<,m,1;Dd$gkTqd6&#G7h<7NU:Ec!AH6=jajaC>Ved(<'Ch1{4?bXmOGb[4GUBY;j?g5RL~zC~VV@jcUE^Pi{,#J'3mfV7t]n~t,y,~0F-XZuHg$LWS|KB=_;7d58-U;{>n?K&My^C+>)#jpCvc%r4%B5=T:uL20/3!ccB=]pYI%_
"""


if __name__ == "__main__":
    print(json.dumps(enclosure()))
