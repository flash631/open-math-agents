"""Planar Gilbert percolation with unit connection radius.

Adapted under Apache-2.0 from laurilehtinen #384437 at
edc346d48f04f94ae4903cfc6e4489c21f36ea2e, following detochenko #284633,
cngilliland #308237, treybeathard-jpg #289243, Qwert-ly #286568 and
mrcoven94 #278732. See README.md for the prior work and proofs.

Changes include terminal relays with a common restart law, nested
Poisson moment bounds, clipped disk containment, directed triangle
masks, joint band corrections and history-specific integration.
"""

import gc
import json
import math
import os
import sys
import time
from fractions import Fraction
from itertools import pairwise
from math import isqrt

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions must be enabled.")
if np.dtype(int).itemsize != 8:
    raise RuntimeError("Use the specified 64-bit NumPy environment.")
start = time.monotonic()


def log(*args):
    print(round(time.monotonic() - start, 2), *args, file=sys.stderr, flush=True)


def upper_bound():
    Q = 4000000

    def ceil(n, d):
        return (n + d - 1) // d

    # Spacing in units of 1/1000 and mean point count in units of 1/Q.
    d = 790
    mu = 4086077

    exp = None

    def init():
        nonlocal exp
        t = np.arange(5 * Q + 1, dtype=np.int64)
        scale = 10**11
        v = scale + 0 * t
        for i in range(38, 0, -1):
            v = scale - v * t // (Q * i)
        exp = (v - 200) // (scale // Q)
        assert exp.min() > 0 and exp.max() <= Q
        assert np.all(exp[1 : 3 * mu + 1] <= exp[: 3 * mu])
        assert exp[1] + 2 <= Q and exp[mu] * 3 > Q

    def points(n):
        j, k = np.tril_indices(n)
        k = j - k
        j = j - k
        X = 3 * (j + k) + 2
        Y = 3 * (j - k)
        I = j + k < n - 1
        x = np.r_[X, X[I] + 2]
        y = np.r_[Y, Y[I]]
        z = []
        for i in range(6):
            z.append((x, y))
            x, y = (x - y) // 2, (3 * x + y) // 2
        return np.stack(z, axis=1).reshape(2, -1)

    def areas(n, sgn):
        # Whole-triangle enclosures. Integrate clipped chord widths by trapezoids.
        X, Y = points(n)
        M = 6 * n
        B = 1000
        assert M % 2 == 0 and sgn in (-1, 1)
        R = (M * 1000 * B + (d - 1 if sgn > 0 else 0)) // d + sgn * (2 * B)
        assert 5 * R >= 6 * M * B
        # The true perturbed radius is >=6M/5 too, so |r'| is at most 3.
        rt = np.array(
            [isqrt((R**2 * 3 - (i * B) ** 2) // 3) for i in range(2 * M + 1)]
        ) + (sgn > 0)
        i = np.arange(-M, M + 1)
        w = np.minimum(M // 2, M - abs(i)) * B
        tab = np.empty((M + 1, M + 1), dtype=np.int32)
        x = (np.arange(M + 1) - M // 2) * B
        for j in range(M + 1):
            t = M * B - rt[abs(i - j)]

            def part(p):
                v = np.sort(p)
                k = np.searchsorted(v, x)
                return k * x - np.r_[0, np.cumsum(v)][k]

            s = part(t - w) - part(t + w) + sgn * 12 * B
            tab[j] = (s * 2 * Q + (3 * B * M * M - 1 if sgn > 0 else 0)) // (
                3 * B * M * M
            )
        return tab[abs(Y), X + M // 2].astype(np.int64).clip(0, Q)

    def extent(M, delta, scale=1):
        # Exact integer part of the horizontal reach in centroid units.
        R = M * 1000 * scale + delta * d
        a = d * scale
        assert 3 * R**2 >= (2 * M * a) ** 2
        return np.array(
            [isqrt((3 * R**2 - (i * a) ** 2) // (3 * a**2)) for i in range(2 * M + 1)]
        )

    def chord_table(M, a, b, inner):
        """Last allowed raw horizontal separation for two triangle types."""
        delta = np.arange(-2 * M, 2 * M + 1)
        root = extent(M, 0)

        def vertices(scale, sign):
            return [
                (-2 * sign * scale, 0),
                (sign * scale, -3 * scale),
                (sign * scale, 3 * scale),
            ]

        out = np.empty((2, 2, len(delta)), np.int32)
        for i, side in enumerate((1, -1)):
            for j, face in enumerate((1, -1)):
                V = {
                    (x - u, y - v)
                    for x, y in vertices(a, side)
                    for u, v in vertices(b, face)
                }
                # Clipping only fills unused rows. Actual vertices stay in the hexagon.
                arc = [x + root[np.minimum(abs(delta + y), 2 * M)] for x, y in V]
                if inner:
                    out[i, j] = np.minimum.reduce(arc)
                    continue
                top = np.maximum.reduce(arc)
                # On each nonhorizontal edge of the difference polygon,
                # x has slope 0 or +/-1 in the scaled height variable.
                for x, y in V:
                    for u, v in V:
                        if v <= y or abs(x - u) not in (0, v - y):
                            continue
                        slope = (u - x) // (v - y)
                        z = 3 * slope * M * 1000
                        sel = ((delta + y) * 2 * d <= z) & (z <= (delta + v) * 2 * d)
                        value = (
                            x - slope * (delta + y) + (1 + abs(slope)) * M * 1000 // d
                        )
                        top = np.where(sel, np.maximum(top, value), top)
                out[i, j] = top
        return out

    def row_limits(M, scale, inner):
        # Combine the two possible residues of target centroids into one
        # safe row prefix. delta = source height minus target height.
        width = chord_table(M, scale, 1, inner)
        dy = np.arange(-2 * M, 2 * M + 1, dtype=np.int32)
        for i in range(2):
            for j in range(2):
                rem = 2 * (j + 1) - scale * 2 * (i + 1) - dy
                width[i, j] -= (width[i, j] - rem) % 6
        r = width.min(1) + 5 if inner else width.max(1)
        return r.ravel()

    def row_origin(M, x, y, scale):
        assert np.all((x - y) % scale == 0)
        q = ((x - y) // scale) % 6
        assert np.all((q == 2) | (q == 4))
        return ((q == 4) * (4 * M + 1) + y + 2 * M).astype(np.int32)

    def pair_mask(n, k, inner, turn=0):
        M = 6 * math.lcm(n, k)
        a, b = M // (6 * n), M // (6 * k)
        limits = chord_table(M, a, b, inner).reshape(-1)
        x, y = points(n)
        u, v = points(k)
        left = 2 * ((x - y) % 6 == 4) * (4 * M + 1) + a * y + 2 * M
        right = ((u - v) % 6 == 4) * (4 * M + 1) - b * v
        result = np.empty((len(x), len(u)), bool)
        for start in range(0, len(x), 128):
            rows = slice(start, start + 128)
            t = limits[left[rows, None] + right[None, :]]
            result[rows] = M + b * u[None, :] - a * x[rows, None] <= t
        if turn:
            return np.roll(result, (turn * n * n, turn * k * k), axis=(0, 1))
        return result

    def band_marks(n, bands):
        # Bounds on mean areas of intersection with horizontal bands.
        M, B = 6 * n, 128
        assert d <= 800 and mu <= 9 * Q // 8 and M <= 5400
        assert 2 * M % bands == 0 and bands % 4 == 0
        h = 2 * M // bands
        X, Y = points(n)
        assert (Y % 3 == 0).all() and (X % 3 != 0).all()
        sg = np.where(X % 3 == 2, 1, -1)
        rt = np.array(
            [
                isqrt(((3 * (M * 1000) ** 2 - (j * d) ** 2) * B**2) // (3 * d**2))
                for j in range(2 * M + 1)
            ]
        )
        left = np.empty((2 * M // 3 + 1, M + 1), dtype=np.int64)
        right = np.empty_like(left)
        x = (np.arange(M + 1) - M // 2) * B

        def traps(p):
            v = np.sort(p)
            k = np.searchsorted(v, x)
            t = 2 * (k * x - np.r_[0, np.cumsum(v)][k])
            return t - np.maximum(0, x - p[0]) - np.maximum(0, x - p[-1])

        u, v = X + M // 2, (Y + M) // 3
        result = []
        for first in range(-M, M, h):
            i = first + np.arange(h + 1)
            w = np.minimum(M // 2, M - abs(i)) * B
            for r in range(2 * M // 3 + 1):
                t = M * B - rt[abs(i - (3 * r - M))]
                left[r] = traps(t - w)
                right[r] = traps(t + w - 1)
            mean = 3 * left[v, u] - right[v, u - 2 * sg]
            mean -= right[v - 1, u + sg] + right[v + 1, u + sg]
            loss = 3 + ceil(15 * h, M)
            mean = (mean - 6 * B * loss) * Q // (9 * B * M**2)
            result.append(np.maximum(0, mean).astype(np.int32))
        return np.array(result)

    def strip_gain(n, bands=8, spacing=64, splits=8, levels=28):
        assert 6 * n >= 2700
        marks = band_marks(n, bands)
        total = marks.sum(0)
        assert total.max() <= Q and sum(int(x.max()) for x in marks) <= Q
        assert Q % spacing == 0
        N = len(total)
        # Nested cuts by total mark, with cumulative lower factors.
        cs = np.minimum((total * levels - 1) // Q, levels - 1).clip(0)
        atten = [0] * levels
        prior = Q
        for j in reversed(range(levels)):
            sel = cs <= j
            if not sel.any():
                continue
            cut = ceil((j + 1) * Q, levels)
            bound = sum(int(a[sel].max()) for a in marks)
            v = max(prior, int(plus(mu * (2 * Q - cut - bound) // (2 * Q))))
            atten[j] = v - prior
            prior = v

        def poly(x, y, up):
            # Sum r=1..5 of mu^(r+1)/(r+1)! times
            # sum t=0..r x^(r-t) y^t, where y counts strict priority.
            def rnd(a, b):
                return ceil(a, b) if up else a // b

            p, q = rnd(x * Q, N), rnd(y * Q, N)
            factor, power, val = Q, Q, mu
            out = np.zeros_like(x)
            for r in range(1, 6):
                val = rnd(val * mu, (r + 1) * Q)
                power = rnd(power * q, Q)
                factor = rnd(factor * p, Q) + power
                out += rnd(val * factor, Q)
            return out

        x, y = points(n)
        arc = x - extent(6 * n, 0)[abs(y)]
        rank = np.empty_like(arc)
        rank[np.argsort(arc, kind="stable")] = np.arange(N) * splits // N

        def pair(j, s, common=False):
            classes = rotate(rank, -j)
            group = rotate(cs, s - j)
            weights = np.array(atten, dtype=np.int64)
            if common:
                group = np.maximum(group, cs)
                residual = np.cumsum(weights[::-1])[::-1]
                lower = residual**2 // Q
                weights = lower - np.r_[lower[1:], 0]
            elif j == s:
                weights[-1] += Q
            index = classes * levels + group
            assert weights.sum() <= 4 * Q
            _c_sum = 0
            _cv = mu
            for _r in range(1, 6):
                _cv = ceil(_cv * mu, (_r + 1) * Q)
                _c_sum += (_r + 1) * _cv
            assert _c_sum * (Q // spacing) * (4 * Q) < 2**63

            def part(a, up):
                # Round other marks up when subtracting, and the winning mark down.
                lower = a // spacing
                upper = (a + spacing - 1) // spacing
                other, first = (upper, lower) if up else (lower, upper)
                width = int(upper.max()) + 1
                mat = np.bincount(
                    index * width + other, minlength=splits * levels * width
                )
                mat = mat.reshape(splits, levels, width)
                np.cumsum(mat, axis=1, out=mat)
                np.cumsum(mat, axis=2, out=mat)
                prev = np.zeros((levels, width), dtype=np.int64)
                for i in reversed(range(splits)):
                    curr = prev + mat[i]
                    mass = poly(curr[:, -1:], prev[:, -1:], up)
                    less = poly(curr[:, :-1], prev[:, :-1], not up)
                    gain = np.maximum(0, mass - less)
                    rows = np.cumsum(gain[:, ::-1], axis=1)[:, ::-1]
                    # A discarded rounding unit is never put on the wrong side.
                    weighted = rows * weights[:, None]
                    adj = np.cumsum(weighted[::-1], axis=0)[::-1]
                    mat[i, :, :-1] = ceil(adj, Q) if up else adj // Q
                    mat[i, :, -1] = 0
                    prev = curr
                return mat.reshape(-1, width)[index, first]

            result = -part(total, True)
            for a in marks:
                result += part(a, False)
            return rotate(np.maximum(0, result * spacing // Q), j)

        fields = {}

        def gains(inds):
            r = np.zeros(N, dtype=np.int64)
            for i in inds:
                for s in inds:
                    if (i, s) not in fields:
                        fields[i, s] = pair(i - 1, s - 1)
                    r += fields[i, s]
            if len(inds) == 2 and inds[1] - inds[0] == 1:
                # Retain the product of two simultaneous attenuation gains.
                r += pair(-1, 0, True) + pair(0, -1, True)
            return r[None, :]

        return total - ceil(10 * Q, (6 * n) ** 2), gains

    def prefix(a):
        for i in range(a.ndim):
            np.cumsum(a, axis=i, out=a)
        return a

    def geometry(n, m, al):
        # Group fine target triangles by the unit square containing the centroid.
        x, y = points(n)
        M = 6 * m
        p = (y + 6 * n) * m // n
        q = (x + 3 * n) * m // n
        bins = p * (M + 1) + q
        X, Y = points(m)
        order = np.argsort(al, kind="stable")
        X, Y = X[order], Y[order]
        i = np.arange(2 * M)
        # Shrink by both circumradii before grouping.
        rt = extent(M, -2 * (n + m), n)

        def indices(a, b):
            xx = X[a:b, None]
            vert = abs(2 * (i - M - Y[a:b, None]) + 1)
            lower = (rt[(vert + 1) // 2] + xx - M // 2).clip(0, M) - 1
            return (lower % (M + 1)).astype(np.uint16)

        # Cache only the column. Row offsets are fixed.
        assert M < 2**16 and 2 * M * (M + 1) < 2**31
        row = (i * (M + 1)).astype(np.int32)
        pairs = [indices(j, j + 1024) for j in range(0, len(X), 1024)]

        def penalty(a, high):
            sums = np.zeros(2 * M * (M + 1), dtype=np.int64)
            np.add.at(sums, bins, a)
            sums = np.cumsum(sums.reshape(2 * M, -1), axis=1)
            sums[:, M] = 0
            size = np.searchsorted(al[order], high, side="right")
            q = np.zeros_like(al)
            for idx in range(0, size, 1024):
                z = pairs[idx // 1024][: size - idx]
                q[order[idx : idx + len(z)]] = sums.ravel()[z + row].sum(1)
            return q // len(x)

        return penalty

    def singleton_setup(n, m, sub, al, au):
        assert n % sub == 0 and sub % m == 0
        scale = n // sub
        M = 6 * n
        x, y = points(sub)
        X, Y = points(n)
        parent = parents(sub, m)
        lower = np.maximum(areas(sub, -1), al[parent])
        upper = np.minimum(areas(sub, 1), au[parent])
        assert (lower <= upper).all()
        x = (x * scale).astype(np.int32)
        y = (y * scale).astype(np.int32)
        rows = M * 2 // 3 + 1
        row = np.arange(rows, dtype=np.int32) * 3 - M
        grid = ((Y + M) // 3) * (M + 1) + X + M // 2
        offset = np.arange(rows, dtype=np.int32) * (M + 1)
        assert (Y % 3 == 0).all() and len(np.unique(grid)) == len(grid)

        inner, outer = row_limits(M, scale, True), row_limits(M, scale, False)
        origin = row_origin(M, x, y, scale)

        def envelope(aa, ids, out):
            sums = np.zeros(rows * (M + 1), dtype=np.int64)
            sums[grid + 1] = aa
            sums = sums.reshape(rows, M + 1)
            np.cumsum(sums, axis=1, out=sums)
            r = outer if out else inner
            q = np.empty(len(ids), dtype=np.int64)
            for i in range(0, len(ids), 1024):
                sel = ids[i : i + 1024]
                horiz = r[origin[sel, None] - row]
                pos = (horiz + x[sel, None] - M // 2 + 1).clip(0, M)
                hint = pos + offset
                q[i : i + 1024] = sums.ravel()[hint].sum(1)
            return ceil(q, (6 * n * n)) if out else q // (6 * n * n)

        return parent.astype(np.int32), lower, upper, envelope

    def W(f, al, penalty, B, H, K, delta, subdata):
        """Bound (1) by threshold integration and the tangents in Section 5."""
        k, lenf = f.shape
        scale = H**k * lenf
        # independent rounding to next grid points
        z = ceil(f * B * H, Q)
        assert z.min() > 0 and z.max() < B * H
        assert (B + 1) ** k < 2**31 and H ** (k + 1) < 2**31
        w = (z % H).astype(np.int32)
        base = (z // H).astype(np.int32)
        del z
        sh = (B + 1,) * k
        correction = ceil(24 * k * Q, 6 * lenf)
        for b in base:
            a = np.bincount(b, minlength=B + 1)
            correction += ceil(mu**2 * int(a @ a), 8 * B * Q * lenf**2)

        def extend(hist, subset):
            x = w[:, subset]
            y = base[:, subset]
            for ii in np.ndindex(*(2,) * k):
                wt = 1
                ix = 0
                for j, h in enumerate(ii):
                    wt = wt * (x[j] if h else H - x[j])
                    ix = ix * (B + 1) + y[j] + h
                np.add.at(hist.ravel(), ix, wt)
            r = prefix(hist.copy()[(slice(None, 0, -1),) * k])
            return r[(slice(None, None, -1),) * k]

        # fixed point 1/Q
        total = extend(np.zeros(sh, np.int64), slice(None))
        if k == 1:
            order = np.argsort(-f[0], kind="stable")
        else:
            n = isqrt(lenf // 6)
            xp, yp = points(n)
            order = np.argsort(xp - extent(6 * n, 0)[abs(yp)], kind="stable")
            del xp, yp
        W = np.full_like(al, -Q)
        parent, lower, upper, envelope = subdata
        singles = {0: np.full_like(lower, -Q)}
        if k == 1:
            singles[-1] = singles[0].copy()

        def e(s):
            return exp[mu * (scale - s) // scale] + 2

        # Discount (10) for counts 2 through 6 and a hit by the chosen point.
        saving = delta.sum(0) * mu // Q
        saving = saving * exp[(k + 1) * mu] // Q
        whole = e(total)
        bucket = np.zeros(sh, dtype=np.int64)
        count = 0
        for i in range(K):
            if ceil((i + 1) * Q, K) < al.min():
                continue
            # tangent
            t = (2 * i + 1) * Q // (2 * K)
            end = t * lenf // Q
            h0 = extend(bucket, order[count:end])
            count = end
            grad = e(total - h0)
            const = ceil(
                int(
                    np.sum(
                        whole
                        - grad
                        + 3
                        - (grad - 3) * ((h0 * Q) // scale) // Q * mu // Q
                    )
                ),
                B**k,
            )
            G = prefix(np.pad(grad, ((1, 0),) * k))
            score = np.zeros(lenf, dtype=np.int64)
            for ii in np.ndindex(*(2,) * k):
                wt = 1
                ix = 0
                for j, h in enumerate(ii):
                    wt = wt * (w[j] if h else H - w[j])
                    ix = ix * (B + 1) + base[j] + h
                score += ceil(G.ravel()[ix] * H // (B**k) * wt, H ** (k + 1))
            score = ceil((score + 2) * mu, Q) - saving
            assert 0 <= score.min() and score.max() <= Q + 100
            # Charge the low scores on the mandatory part of the hit region.
            val = Q
            high = ceil((i + 1) * Q, K)
            for shift in (
                [0, 60000, 125000, 195000, 285000, 395000, 550000]
                if B == 960
                else ([0, 140000] if k == 3 else [0])
            ):
                # Shifts are in millionths. Every chosen quantile is valid.
                ind = lenf - 1 - max(0, t - shift * (Q // 10**6)) * lenf // Q
                v = np.partition(score, ind)[ind]
                extra = ceil(int(np.maximum(score - v, 0).sum()), lenf)
                J = penalty(np.maximum(v - score, 0), high) if B == 960 or k == 3 else 0

                def objective(x, v=v):
                    return ceil(int(v) * x, Q) - (Q - exp[mu * x // Q] - 2) // (2**k)

                val = np.minimum(
                    val,
                    const
                    + extra
                    + np.maximum(objective(np.maximum(al, i * Q // K)), objective(high))
                    + correction
                    - J,
                )
            W = np.where(al <= high, np.maximum(W, val), W)
            # For exactly one parent point the hit set is also bounded from above.
            v = int(mu) * int(exp[mu * t // Q]) // (Q * 2**k)

            def line(x, v=v):
                return ceil(v * x, Q) - (Q - exp[mu * x // Q] - 2) // (2**k)

            pick = np.flatnonzero((lower <= high) & (upper >= i * Q // K))
            allowance = np.maximum(
                line(np.maximum(lower[pick], i * Q // K)),
                line(np.minimum(upper[pick], high)),
            )
            for j in [0, -1] if k == 1 else [0]:
                field = rotate(score, j)
                hi = envelope(np.maximum(field - v, 0), pick, True)
                lo = envelope(np.maximum(v - field, 0), pick, False)
                one = const + correction + hi - lo + allowance
                one = np.minimum(val[parent[pick]], one)
                singles[j][pick] = np.maximum(singles[j][pick], one)
        assert val.max() < 0  # Whole-cell test at the seed.
        return W, list(singles.values())

    def parents(n, k):
        assert n % k == 0
        u, v = points(n)[:, : n * n]
        a, b = u + v, u - v
        den = 6 * (n // k)
        assert np.all((a % den != 0) & (b % den != 0) & (a % den + b % den != den))
        j = a // den + b // den
        labels = (
            j * (j + 1) // 2 + a // den + (a % den + b % den > den) * (k * (k + 1) // 2)
        )
        out = np.concatenate([labels + i * k * k for i in range(6)])
        assert np.all(np.bincount(out) == (n // k) ** 2)
        return out

    def mirror(n):
        a, b = points(n)
        M = 6 * n
        keys = b * (M + 1) + a
        order = np.argsort(keys)
        out = order[np.searchsorted(keys[order], a - b * (M + 1))]
        assert np.array_equal(a[out], a) and np.array_equal(b[out], -b)
        return out

    def psi(x):
        # sum of x^j/(j+1)! for j=1..5
        v = x // 2
        s = v.copy()
        for i in range(3, 7):
            v = v * x // (i * Q)
            s += v
        return s

    def bridge(m, envelopes, subdata, r=20, k=10):
        """Density guaranteed on each mark triangle, uniformly in the ancestor."""
        L = 6 * math.lcm(r, k)
        N, C = 6 * r * r, 6 * k * k
        assert L <= 1200 and N <= 2400 and C <= 2400

        def direct_mask():
            a, b = L // (6 * r), L // (6 * k)
            x, y = a * points(r)
            u, v = b * points(k)
            dx = u + 3 * L // 2 - x[:, None]
            dy = v + 3 * L // 2 - y[:, None]

            def vertices(x, scale):
                sign = np.where((x // scale) % 3 == 2, scale, -scale)
                return ((-2 * sign, 0 * sign), (sign, 3 * sign), (sign, -3 * sign))

            ok = np.ones((N, C), bool)
            for xp, yp in vertices(x, a):
                for xq, yq in vertices(u, b):
                    horiz = dx + xq - xp[:, None]
                    vert = dy + yq - yp[:, None]
                    ok &= d * d * (3 * horiz**2 + vert**2) <= 3 * (L * 1000) ** 2
            return ok

        eu = ceil(Q * Q, int(exp[mu]))
        al, au = areas(r, -1), areas(r, 1)
        assert al.min() > 0 and (al <= au).all()
        d1 = exp[ceil(mu * (rotate(au, 1) + rotate(au, -1)), Q)]
        linked = pair_mask(r, r, True)
        not_reached = ~pair_mask(r, r, False, 1)
        relay = pair_mask(r, r, True, 2)

        # Equation (8), before multiplying by H and dividing by the mean.
        # Integer sums of products of zeros and ones.
        hit = pair_mask(r, r, True, 1).astype(np.float64)
        counts = hit.sum(1).astype(np.int64)
        both = (hit @ hit.T).astype(np.int64)
        union = (counts[:, None] + counts - both) * Q // N
        a = rotate(al, 1)
        union = np.maximum(union, np.maximum(a[:, None], a))
        d2 = exp[mu * (union + np.roll(union, (-2 * r * r,) * 2, axis=(0, 1))) // Q] + 2
        del hit, both, union

        # Anchor on the last occupied ancestor triangle in a fixed order.
        x, y = points(r)
        rank = np.argsort(x + extent(6 * r, 0)[abs(y - 3 * r)], kind="stable")
        low = np.vstack([linked[rank], np.ones(N, bool)])
        high = np.maximum.accumulate(pair_mask(r, r, False)[rank], axis=0)
        high = np.vstack([high, np.ones(N, bool)])
        entry = np.argmax(high, axis=0)
        bins = np.minimum(entry[:, None], entry)
        w = np.zeros(N + 1, np.int64)
        np.add.at(w, bins, d2)
        miss = (int(w.sum()) - np.cumsum(w)) // (N * N)
        u = mu * (N - high.sum(1)) // N
        coeff = np.full_like(u, Q // 2)
        term = coeff.copy()
        for j in range(3, 8):
            term = term * u // (j * Q)
            coeff += term
        coeff = coeff * mu // Q * mu // Q
        multi = ceil(ceil(int(d2.sum()), N * N) * (eu - Q - mu), Q) - miss * coeff // Q
        assert multi.min() >= 0
        del d2, bins
        low = low.astype(np.float64)
        high = high.astype(np.float64)

        # Marks and the masks certifying access to them.
        from_s = pair_mask(r, k, True)
        from_p = direct_mask()
        blocked = ~pair_mask(r, k, False, 1)
        candidates = (~pair_mask(r, k, True, 1)).sum(1)
        assert candidates.max() <= C
        reverse = mirror(r)
        # Additional points in P and Y. Sum powers of the extra mass
        # against the same target configurations as for the incoming odds.
        chi = not_reached.astype(np.float64)
        co = (chi @ chi.T).astype(np.int64)
        contacts = N - co

        def extra_mass(dirs, allowed, arg):
            lowest = int(exp[mu * len(dirs)])
            factor = sum(
                np.roll(contacts, ((j - 1) * r * r,) * 2, axis=(0, 1)) for j in dirs
            )
            joint = exp[ceil(mu * factor, N)]
            v = sum(rotate(al, j) for j in dirs)
            upper = (exp[mu * v // Q] + 2)[:, None]
            assert np.all(joint >= lowest) and np.all(joint <= Q)
            mm = (joint - lowest).astype(np.float64) @ allowed.astype(np.float64)
            first = mm.astype(np.int64) * mu // (Q * N)
            den = np.maximum(1, upper - lowest)
            tail = first // 2
            term = first
            for power in range(2, 6):
                term = term * first // (power * den)
                tail += term // (power + 1)
            return tail + lowest * psi(arg) // Q

        p_tail = extra_mass((1, -1), not_reached, mu * (Q - rotate(au, 4)) // Q)
        a_x = mu * (Q - rotate(areas(k, 1), 4)) // Q
        add_y = [extra_mass(f, blocked, a_x) for f in [(0, 1), (0, 1, -1)]]
        assert 0 <= p_tail.min() and p_tail.max() < Q and N * Q < 2**34
        packed = chi * (2**34 + p_tail)
        p_full = int(exp[2 * mu]) * int(psi(np.array(mu))) // Q
        del chi, p_tail, co
        # Pack the number of available S triangles and the sum of their extra masses.
        assert N * (2**34 + Q) < 2**53
        y_to_s = relay.astype(np.float64)
        active = not_reached.any(0)

        fields, single_cost, multi_cost = [], [], []
        parent, _, upper = subdata
        fine_al = areas(isqrt(len(parent) // 6), -1)
        up = exp[mu * (rotate(fine_al, 1) + rotate(fine_al, -1)) // Q] + 2
        small = parents(m, r)[parent]

        for f in [2, 3]:
            levels = (0, 1) if f == 2 else (0, 1, -1)
            df = exp[ceil(mu * sum(rotate(au, j) for j in levels), Q)]
            fields.append(df)
            # Every point's hit region is contained in the full cell.
            # Bound the singleton cost jointly on the small triangles.
            w, w1 = envelopes[f]
            # W uses the negative turn in the adjacent-pair calculation.
            if f == 2:
                w1 = w1[mirror(isqrt(len(w1) // 6))]

            whole = ceil(eu * (ceil(Q - int(exp[mu]), 2**f) + int(w.min())), Q)
            a = ceil(eu * (ceil(Q - exp[ceil(mu * upper, Q)], 2**f) + w1), Q)
            assert whole > 0 and a.min() > 0
            cost = ceil(up * np.minimum(whole, a), Q)
            coarse = np.zeros(N, np.int64)
            np.maximum.at(coarse, small, cost)
            single_cost.append(coarse)
            multi_cost.append(ceil(multi * whole, mu))

        # Choose uniformly among accessible candidates. The opposite
        # side may have no relay, leaving only direct connections.
        def density_factor(t):
            return np.maximum(exp[t], (Q - exp[t] - 2) * Q // np.maximum(t, 1))

        direct_cap = from_p.sum(1)[reverse]
        void = exp[ceil(mu * (Q - rotate(al, -1)), Q)]
        other = candidates[reverse][None, :]
        cap = (candidates[None, :] + other) * Q
        cap = cap - void[:, None] * np.maximum(0, other - direct_cap[:, None])
        phi3 = density_factor(ceil(mu * cap, C * Q))
        phi2 = density_factor(ceil(mu * candidates, C))
        del cap
        all_relays = packed @ y_to_s.T
        gain = np.zeros((2, N, C), np.int64)
        for j in range(C):
            yy = blocked[:, j]
            if not yy.any():
                continue
            ss = from_s[:, j] & active
            # Intersect from_s with the eligible relay set, or subtract
            # the complement from a precomputed count and sum.
            remove = 2 * ss.sum() > active.sum()
            choose = active & ~ss if remove else ss
            total = packed[:, choose] @ y_to_s[yy][:, choose].T
            if remove:
                total = all_relays[:, yy] - total
            total = total.astype(np.int64)
            count, extra = total >> 34, total % (2**34)
            assert 0 <= count.min() and count.max() <= N and extra.max() < N * Q
            frac = extra // np.maximum(count, 1)
            direct = from_p[:, j]
            prob = np.maximum(0, Q - exp[mu * count // N] - 2)
            prob[direct] = Q
            frac[direct] = p_full
            a = (d1[:, None] + frac) * prob // Q
            a *= linked[:, yy]
            assert 0 <= a.min() and a.max() <= 2 * Q
            for f in range(2):
                b = fields[f][yy] + add_y[f][yy, j]
                assert 0 <= b.min() and b.max() <= 2 * Q
                if f == 0:
                    raw = a @ (b * phi2[yy] // Q)
                else:
                    raw = (a * phi3[:, yy] // Q) @ b
                gain[f, :, j] = (raw // (N * Q)) * mu // Q * mu // Q

        log("relay integrals")

        def rates(arr, single, multi):
            # All dense products below select sums of small exact integers.
            # Each dot product, including all partial sums, is exact binary64.
            assert 0 <= arr.min() and arr.max() < 8 * Q
            assert single.max() <= 2 * Q and multi.max() <= 2 * Q
            assert single.min() >= 0 and multi.min() >= 0

            def works(v):
                raw = arr - ceil(single[:, None] * v, Q)
                pos = low @ np.maximum(raw, 0).astype(np.float64)
                neg = high @ np.minimum(raw, 0).astype(np.float64)
                value = (pos + neg).astype(np.int64)
                return np.all(value * Q >= (N * multi[:, None]) * v, axis=0)

            a = np.zeros(C, np.int64)
            b = np.minimum(Q, ceil(arr.sum(0) * Q, int(single.sum() + N * multi[-1])))
            for _ in range(10):
                mid = (a + b + 1) // 2
                ok = works(mid)
                a, b = np.where(ok, mid, a), np.where(ok, b, mid - 1)
            assert (a >= 0).all() and (a <= Q).all() and works(a).all()
            return a

        par = parents(m, k)
        densities = [
            rates(a, b, c)[par] for a, b, c in zip(gain, single_cost, multi_cost)
        ]
        common = np.minimum(*densities)
        rate = int(common.sum()) // len(common)
        assert 0 < 2 * rate < Q and 0 <= common.min() and common.max() <= Q
        log(
            "relay densities, pair, triple, common",
            *[int(v.sum()) // len(v) for v in densities],
            rate,
        )
        return common, rate

    def restart_laws(m, mass, al, au, side, integral):
        """Tests at a new root, and cut laws seen from its ordinary children."""
        # Densities are symmetric up to reflection of the whole construction.
        for bits in range(1, 8):
            fields = [rotate(al, j) for j in range(3) if bits & (1 << j)]
            cost = exp[mu * sum(fields) // Q] + 2
            assert int(mass @ cost) * 2 ** len(fields) < int(mass.sum()) * Q
        reflect = mirror(m)
        bound = np.full_like(al, Q)
        cases = []
        for j in range(3):
            flanks = [a - j for a in range(3) if a != j]
            ref = rotate(mass, -j)
            for bits in range(4):
                fl = [f for b, f in enumerate(flanks) if bits & (1 << b)]
                dupper = (
                    exp[mu * sum((rotate(al, f) for f in fl), np.zeros_like(al)) // Q]
                    + 2
                )
                dlower = exp[
                    ceil(mu * sum((rotate(au, f) for f in fl), np.zeros_like(au)), Q)
                ]
                upper = ceil(ref * dupper, Q)
                lower = ref * dlower // Q
                for s in flanks:
                    if s not in fl:
                        lower = lower * rotate(side, s) // Q
                h0 = integral(lower)
                miss = ceil(int(upper.sum()), len(upper)) - integral(upper)
                assert (h0 > 0).all() and (miss >= 0).all()
                b = h0 * Q // (h0 + miss)
                bound = np.minimum(bound, np.minimum(b, b[reflect]))
                cases.append((lower, upper))
                cases.append((lower[reflect], upper[reflect]))
        log("new root minimum hit", int(bound.min()))
        assert len(cases) == 24
        return bound, cases

    def dominance(m, w, w1, parent, h, d2, nside, mc=20):
        """Additional saving when every forward disk is contained in one disk
        after clipping to the target. See Section 7.5 for the eligible cuts.
        """
        M = 6 * m
        x, y = points(m)
        N = len(x)
        s = m // mc
        u, v = points(mc)
        C = len(u)
        kind = ((x - y) % 6 == 4).astype(int)
        other = ((u - v) % 6 == 4).astype(int)
        par = parents(m, mc)
        W = np.full(C, Q, np.int64)
        H = W.copy()
        np.minimum.at(W, par, w)
        np.minimum.at(H, par, h)
        lower = chord_table(M, 1, 0, True)[:, 0]
        upper = chord_table(M, s, 0, False)[:, 0]
        height = np.arange(-M, M + 1)
        half = np.minimum(M // 2, M - abs(height))
        outer = s * u - M + upper[other, s * v - height[:, None] + 2 * M]
        d0 = int(exp[nside * mu])
        assert d2.shape == (C, C) and d0 <= d2.min() and d2.max() <= Q
        value = np.empty(N, np.int64)
        for i in range(0, N, 128):
            sl = slice(i, i + 128)
            reach = (
                x[sl, None] - M + lower[kind[sl, None], y[sl, None] - height + 2 * M]
            )
            gap = reach < half
            # Include 0 so competing distinguished points are impossible.
            left = np.maximum(0, np.where(gap, height + M - 1, M).min(1))
            right = np.minimum(2 * M, np.where(gap, height + M + 1, M).max(1))
            ok = w[sl, None] <= W
            for row in (left, right, np.full(len(left), M, np.int64)):
                ok &= reach[np.arange(len(left)), row, None] > outer[row]
            count = ok.sum(1)
            best = np.maximum(h[sl, None], H)
            pair = ((best * d2[par[sl]] // Q) * ok).sum(1)
            value[sl] = (pair // C) * mu // Q
            # For two or more other points use a single lower bound on D.
            mass = mu * count // C
            rest = np.maximum(0, plus(mass) - Q - mass)
            value[sl] += (
                rest * d0 // Q * ((best * ok).sum(1) // np.maximum(1, count)) // Q
            )
        assert 0 <= value.min() and value.max() <= 3 * Q
        diff = (w[parent] - w1) * 250
        gain = int((diff * value[parent] // Q).sum()) * mu // len(parent)
        log("containment gain", gain // Q)
        return gain

    def discount(m, al, au, j, rate):
        # Lower field for the guaranteed joint-failure reduction.
        assert j in (1, 3)
        b = np.maximum(0, Q - exp[mu * al // Q] - 2)
        if j == 1:
            d2 = exp[ceil(mu * (au + rotate(au, -1)), Q)]
            diff = np.maximum(0, exp[ceil(mu * rotate(au, 1), Q)] - exp[mu] - 2)
            inc = operator(m, True)(d2 * diff // Q)
            b = exp[mu] * (b // 4 + mu * inc // Q) // Q
        else:
            b = b // 4
        return rate * b // Q

    def upper(n=480, m=80):
        init()
        log("init done")
        b = Fraction(189, 100)
        assert (
            4 * Fraction(d, 1000) ** 2 < 3
            and 3 * (b * Fraction(d, 1000) ** 2) ** 2 > 4 * Fraction(mu, Q) ** 2
        )
        assert Q < mu <= 9 * Q // 8 and exp[mu] + 2 < Q // 2
        a, u = strip_gain(n)
        gc.collect()
        al, au = areas(m, -1), areas(m, 1)
        assert 0 < al.min() and au.max() <= Q and np.all(al <= au)
        assert 0 < a.min() and a.max() <= Q
        f = exp[a * mu // Q] + 2
        f = np.array([np.roll(f, i * n * n) for i in [-1, 0, 1]])
        subdata = singleton_setup(n, m, m * 3, al, au)
        log("geometry prep")
        results = {}
        shapes = [[1], [0, 1], [0, 2], [0, 1, 2]]
        pen = geometry(n, m, al)
        for j in [1, 3, 0, 2]:
            inds = shapes[j]
            log("computing W for shape", j)
            res, singles = W(
                f[inds],
                al,
                pen,
                [400, 960, 140, 68][j],
                [256, 128, 128, 64][j],
                [23, 48, 10, 19][j],
                u(inds),
                subdata,
            )
            results[j] = (res, singles)
        assert [len(results[j][1]) for j in range(4)] == [2, 1, 1, 1]
        del u, a, f, pen
        subdata = subdata[:3]
        gc.collect()
        envelopes = {k: (results[j][0], results[j][1][0]) for j, k in [(1, 2), (3, 3)]}
        root_mass, rate = bridge(m, envelopes, subdata)
        gc.collect()
        mess, root_checks, two = messages(m, al, au, root_mass)
        for j, (res, singles) in results.items():
            inds = shapes[j]
            log("testing shape", j)
            margin = max(
                int(np.maximum(res, 0) @ hi) + int(np.minimum(res, 0) @ lo)
                for lo, hi in root_checks
            )
            log("largest signed root upper sum", margin)
            assert margin < 0
            gaps = []
            parent = subdata[0]
            for index, w1 in enumerate(singles):
                log("orientation", index)
                assert (w1 <= res[parent]).all() and w1.min() > -(Q // 10)
                if j not in (1, 3):
                    gaps.append(test(m, res, al, au, mess, w1, subdata))
                    continue
                cut = discount(m, al, au, j, rate)
                reduced, refined = res - cut, w1 - cut[parent]
                both = side = 0
                if j == 1:
                    h, t = mess[:2]
                    both = dominance(m, reduced, refined, parent, h, two[2], 2)
                    joint = (
                        np.minimum(h * rotate(t, 1), rotate(h, -1) * rotate(t, -2)) // Q
                    )
                    side = dominance(m, res, w1, parent, joint, two[1], 1)
                gaps.append(
                    test(m, reduced, al, au, mess, refined, subdata, True, both)
                )
                gaps.append(test(m, res, al, au, mess, w1, subdata, False, side))
            gap = min(gaps)
            log(
                "shape, maximum W in table units, minimum slack in billionths",
                inds,
                int(res.max()),
                gap,
            )
        return b

    def rotate(x, i):
        return np.roll(x, i * (len(x) // 6))

    def odds(v):
        return v * Q // (Q + v)

    def plus(x):  # exp(x), rounded down
        return Q * Q // (exp[x] + 2)

    # Inner hits or guaranteed misses, integrated by horizontal prefixes.
    def operator(m, hit):
        x, y = points(m)
        M = 6 * m
        # disk to right target. returns avg mask(a,b) f(b) where a in source
        v = row_limits(M, 1, hit)
        origin = row_origin(M, x, y, 1)
        # hit x_b <= x_a - M + v
        bins = (M + y) * (M + 1) + M // 2 + x
        # Only occupied rows contribute. Cache the prefix indices for repeated calls.
        assert len(np.unique(bins)) == len(bins)
        i = np.unique(M + y)

        def block(t):
            end = (v[origin[t, None] + M - i] + x[t, None] - M // 2).clip(-1, M - 1)
            return ((end % (M + 1)) + i * (M + 1)).astype(np.int32)

        indices = [block(slice(j, j + 1024)) for j in range(0, len(x), 1024)]

        def apply(f, raw=False):
            rows = np.zeros((2 * M + 1) * (M + 1), dtype=np.int64)
            rows[bins] = f
            rows = np.cumsum(rows.reshape(-1, M + 1), axis=1)
            rows[:, M] = 0
            a = np.concatenate([rows.ravel()[idx].sum(1) for idx in indices])
            selected = a if hit else f.sum() - a
            return selected if raw else selected // len(x)

        return apply

    def level_masses(op, f, tests):
        # Number of qualifying triangles at each level. There are <2^16
        # labels. Each base-65536 digit fits even on the full set.
        assert len(f) < 65536
        for start in range(0, len(tests), 3):
            levels = tests[start : start + 3]
            code = sum(
                (f >= v).astype(np.int64) << (16 * k) for k, v in enumerate(levels)
            )
            counts = rotate(op(rotate(code, 3), True), 3)
            for j in range(len(levels)):
                yield ((counts >> (16 * j)) & 65535) * Q // len(f)

    def messages(m, al, au, root_mass):
        inside = operator(m, True)

        def residual(fl):
            return exp[
                ceil(
                    mu * (len(fl) * Q - int(np.min(sum(rotate(al, i) for i in fl)))), Q
                )
            ]

        # Starting cut odds with the far endpoint on the left.
        def single(fl):
            r = residual(fl)
            # centers y in grandparent (left cell) connected to x in parent via rotation by pi
            more = np.maximum(0, exp[ceil(mu * sum(rotate(au, i) for i in fl), Q)] - r)
            bonus = rotate(inside(rotate(more, 3)), 3)
            return (r * (plus(mu * rotate(al, 3) // Q) - Q) + mu * bonus) // Q

        h = odds(np.minimum.reduce([single(fl) for fl in [[-1, 1], [1, 2], [-1, -2]]]))
        # sibling with up to 3 failures
        t = odds(residual([-1, 0, 1]) * (plus(mu * al // Q) - Q) // Q)
        hit_area = rotate(al, 3)
        z = mu * hit_area // Q

        # The hit mass with empty exterior, for each query, is
        # bounded using either an average or the maximum over inserted points.
        def integral(f):
            return rotate(inside(rotate(f, 3)), 3)

        def above(t):
            return ceil(Q * Q, exp[t])

        em = np.maximum(0, plus(z) - Q)

        def interior(g, single, dmin, n_int=16):
            first = integral(g * single // Q) * mu // Q
            z2 = z * z // Q
            z3 = z2 * z // Q
            ser = z // 2 + z2 // 6 + z3 // 24 + (z3 * z // Q) // 120
            avg = integral(g) * ser // Q * mu // Q
            low, high = int(g.min()), int(g.max())
            mx = low * np.maximum(0, em - z) // Q
            levels = [low + (high - low) * i // n_int for i in range(1, n_int + 1)]
            masses = level_masses(inside, g, levels)
            for i in range(1, n_int + 1):
                t = low + (high - low) * i // n_int
                prev = low + (high - low) * (i - 1) // n_int
                mass = np.minimum(hit_area, next(masses))
                others = above(ceil(mu * (hit_area - mass), Q))
                coeff = np.maximum(0, plus(z) - others - ceil(mu * mass, Q))
                mx += (t - prev) * coeff // Q
            return first + dmin * np.maximum(mx, avg) // Q

        # For insertion into a NONEMPTY set, account for compulsory overlap.
        def shared():
            M = 6 * m
            x, y = points(m)
            a, b = M // 2, M // 2
            result = []
            rt = extent(M, -2)
            roots = np.fromiter((isqrt(Q * i) for i in range(Q + 1)), dtype=np.int64)
            for i in range(6):
                target = Q * (x + M - a <= rt[abs(y - b)])
                result.append(roots[inside(target)])
                a, b = (a - b) // 2, (3 * a + b) // 2
            return result

        roots = shared()

        def improve_single(fl, high):
            if not fl:
                return np.full_like(al, Q)
            a = np.array(
                [[rotate(roots[(i - j) % 6], j) for j in fl] for i in range(6)]
            )
            total = (a.min(axis=0) ** 2).sum(axis=0) // Q
            weights = [[1] * len(fl)]
            if len(fl) == 2:
                weights += [[j, 8 - j] for j in range(1, 8) if j != 4]
            for weights_i in weights:
                proj = sum(w * a[:, k] for k, w in enumerate(weights_i)).min(axis=0)
                total = np.maximum(
                    total, proj**2 // (Q * sum(w * w for w in weights_i))
                )
            assert total.min() >= 0 and (total <= high).all()
            return exp[ceil(mu * (high - total), Q)]

        plans = {}

        def prepare(fl):
            if fl in plans:
                return plans[fl]
            low = sum((rotate(al, j) for j in fl), np.zeros_like(al))
            high = sum((rotate(au, j) for j in fl), np.zeros_like(al))
            dmin = exp[mu * len(fl)]
            single = exp[ceil(mu * high, Q)]
            inc = improve_single(fl, high)
            du = np.minimum(Q, exp[mu * low // Q] + 2)
            lower, upper = int(du.min()) - 1, int(du.max())
            R = 24 if fl else 1
            # Bound the total exterior deficit by summing all suffixes.
            tail = np.zeros_like(al)
            denom, amount = 0, 0
            tests = []
            L = dmin * em // Q
            levels = [
                lower + (upper - lower) * j // R + 1 for j in range(R - 1, -1, -1)
            ]
            masses = level_masses(inside, du, levels)
            for j in range(R, 0, -1):
                u = lower + (upper - lower) * j // R
                left = lower + (upper - lower) * (j - 1) // R
                mask = Q * (du > left)
                b = np.minimum(Q, ceil(int(mask.sum()), len(du)) - next(masses))
                top = np.maximum(tail, above(ceil(mu * b, Q)) - Q)
                weight = top - tail
                tail = top
                bonus = integral(np.maximum(0, u * inc // Q - dmin))
                insertion = L + mu * bonus // Q
                denom = denom + weight * u
                amount = amount + weight * insertion
                tests.append((amount // Q, np.maximum(1, ceil(denom, Q))))
            plans[fl] = single, dmin, tests
            return plans[fl]

        # Given a point p and a query x, integrate the gain in failure mass
        # when p and a second point y in the hit region miss common targets.
        mc, mt = 20, 60
        Nc, Nt = 6 * mc**2, 6 * mt**2
        assert m % mc == mt % mc == 0
        xr, yr = points(mc)
        par = parents(m, mc)

        guaranteed = pair_mask(mc, mc, True)
        missed = ~pair_mask(mc, mc, False)
        assert not np.any(guaranteed & missed)

        # Count common misses by an exact bit intersection.
        def common_misses():
            raw = np.packbits(~pair_mask(mc, mt, False), axis=1)
            rows = [int.from_bytes(row.tobytes(), "little") for row in raw]
            result = np.empty((Nc, Nc), np.int32)
            for i, r in enumerate(rows):
                result[i, : i + 1] = [(r & s).bit_count() for s in rows[: i + 1]]
                result[:i, i] = result[i, :i]
            return result

        both_miss = common_misses()

        # The columns selected by a given query in each row form a suffix.
        def disk_sums():
            order = np.lexsort((xr, yr))
            g = guaranteed[order]
            breaks = np.r_[0, 1 + np.flatnonzero(np.diff(yr[order])), Nc]
            idx = np.array([b - g[a:b].sum(0) for a, b in pairwise(breaks)])
            assert np.array_equal(
                g, np.arange(Nc)[:, None] >= np.repeat(idx, np.diff(breaks), axis=0)
            )

            def integrate(src):
                out = np.empty_like(src, dtype=np.int64)
                for first in range(0, Nc, 128):
                    r = slice(first, first + 128)
                    p = np.cumsum(src[r, order], axis=1, dtype=np.int64)
                    p = np.pad(p, ((0, 0), (1, 0)))
                    s = np.zeros_like(p[:, :-1])
                    for i, stop in zip(idx, breaks[1:]):
                        s += p[:, stop, None] - p[:, i]
                    out[r] = s
                return out

            return integrate

        integrate_pairs = disk_sums()

        def to_coarse(f, high):
            out = np.full(Nc, 0 if high else int(f.max()), np.int64)
            (np.maximum if high else np.minimum).at(out, par, f)
            return out

        anchored = {}
        two = {}

        def pair_tables(fl):
            if fl in anchored:
                return anchored[fl]
            d0 = int(exp[mu * len(fl)])
            unhit = sum(np.roll(both_miss, (j * mc * mc,) * 2, axis=(0, 1)) for j in fl)
            d2 = exp[ceil(mu * (len(fl) * Nt - unhit.astype(np.int64)), Nt)]
            assert int(d2.min()) >= d0
            if fl in ((-1, 1), (-1,)):
                two[len(fl)] = d2
            B = (integrate_pairs(d2 - d0) // Nc) * mu // Q
            low = sum(rotate(al, j) for j in fl)
            du = np.minimum(Q, exp[mu * low // Q] + 2)
            dlo, dhi = to_coarse(du, False), to_coarse(du, True)
            # More insertions reuse the very same missed target lists.
            D = np.maximum(dhi - d0, 1)[:, None]
            assert B.max() < 2 * Q and np.all(B * Q <= mu * D)
            v, inside_total, outside_total = B, B // 2, B.copy()
            for k in range(2, 7):
                v = v * B // (k * D)
                inside_total += v // (k + 1)
                outside_total += v
            assert max(inside_total.max(), outside_total.max()) < 3 * Q

            # Additional exterior points of strictly larger rank may coexist.
            order = np.argsort(dlo, kind="stable")
            start = np.searchsorted(dlo[order], dhi, side="right")
            count = np.cumsum(missed[order[::-1]], axis=0, dtype=np.int32)[::-1]
            count = np.pad(count, ((0, 1), (0, 0)))[start].astype(np.int64)
            prior = np.maximum(Q, plus(mu * count // Nc))
            inside_total *= guaranteed
            outside_total *= missed
            W = 40
            a, b = int(du.min()) - 1, int(du.max())
            tail = den = 0
            tests = []
            levels = [a + (b - a) * l // W + 1 for l in range(W - 1, -1, -1)]
            masses = level_masses(inside, du, levels)
            for l in range(W, 0, -1):
                edge = a + (b - a) * l // W
                mask = Q * (du > a + (b - a) * (l - 1) // W)
                mass = np.minimum(Q, ceil(int(mask.sum()), len(du)) - next(masses))
                t = np.maximum(tail, above(ceil(mu * mass, Q)) - Q)
                den = den + (t - tail) * edge
                tests.append((t, np.maximum(1, ceil(den, Q))))
                tail = t
            ans = (
                inside_total.astype(np.int32),
                outside_total.astype(np.int32),
                prior.astype(np.int32),
                dlo,
                d0,
                tests,
            )
            anchored[fl] = ans
            return ans

        def strengthen(fl, g, trial, interior_floor):
            inner, outer, prior, dlo, d0, tests = pair_tables(fl)
            gmin = to_coarse(g, False)
            plusH = ((gmin @ inner) // Nc // Q) * mu // Q
            HH = interior_floor + plusH[par]
            L = d0 * em // Q
            Lmax = to_coarse(L, True)
            base = trial.copy()
            for it in range(2):
                odds0 = to_coarse(base, False)
                lift = np.empty(Nc, np.int64)
                for start in range(0, Nc, 160):
                    k = slice(start, start + 160)
                    head = np.maximum(
                        0, dlo[:, None] * odds0[None, k] // Q - Lmax[None, k]
                    )
                    B = outer[:, k]
                    val = (
                        np.minimum(B, head) * prior[:, k] // Q
                        + gmin[:, None] * np.maximum(0, B - head) // Q
                    )
                    lift[k] = val.sum(axis=0) // Nc
                rhs = HH + (lift * mu // Q)[par]
                step = 64 * Q
                for mass, den in tests:
                    step = np.minimum(step, (rhs + mass * L // Q) * Q // den)
                base = np.maximum(step, base)
            return odds(base)

        profiles, side_profiles = [], []
        outside = operator(m, False)

        def miss_bound(g, single, fl):
            # The omitted event is a singleton with a compulsory miss.
            # For the normalizer, the minimum never exceeds an average.
            low = sum((rotate(al, j) for j in fl), np.zeros_like(al))
            du = np.minimum(Q, exp[mu * low // Q] + 2)
            den = ceil(int(du.sum()) * int(above(mu) - Q), len(du) * Q)
            field = g * single // Q
            return rotate(outside(rotate(field, 3)), 3) * mu // den

        def fifo_bound(fl, complement, fresh, extra, single):
            # All actual successes in this cut have fresh, nonempty
            # children. Split off singleton exteriors in the tail sums.
            all_g = np.full_like(al, Q)
            for s in complement:
                all_g = all_g * rotate(fresh, s) // Q
            multi_in = extra - integral(all_g * single // Q) * mu // Q
            ceil_fresh = np.minimum(
                Q, ceil((Q - exp[ceil(mu * au, Q)]) * Q, Q - exp[mu] - 2)
            )
            rates = np.full_like(al, Q)

            def cases():
                for bits in range(1 << len(complement)):
                    lo, hi = np.full_like(al, Q), np.full_like(al, Q)
                    for j, s in enumerate(complement):
                        if bits & (1 << j):
                            lo = lo * rotate(fresh, s) // Q
                            hi = ceil(hi * rotate(ceil_fresh, s), Q)
                    yield lo, hi

            if not fl:
                v = ceil(mu * (Q - hit_area), Q)
                tail = np.maximum(0, above(v) - Q - v)
                for lo, hi in cases():
                    inside0 = multi_in + integral(lo) * mu // Q
                    out = ceil(int(hi.sum()), len(hi)) - integral(hi)
                    miss = np.maximum(1, tail + ceil(mu * out, Q))
                    ratio = em + inside0 * Q // miss
                    rates = np.minimum(rates, odds(np.minimum(64 * Q, ratio)))
                return rates
            # For one failed direction, use a decreasing list of bins.
            upper = np.minimum(Q, exp[mu * sum(rotate(al, x) for x in fl) // Q] + 2)
            left, right = int(upper.min()) - 1, int(upper.max())
            count = 16
            levels = [left + (right - left) * i // count for i in range(count + 1)]
            inc = improve_single(fl, sum(rotate(au, x) for x in fl))
            dmin = int(exp[mu * len(fl)])
            rows = []
            for i in range(count, 0, -1):
                select = upper > levels[i - 1]
                b = np.minimum(
                    Q, ceil(int(select.sum()) * Q, len(upper)) - integral(Q * select)
                )
                z0 = ceil(mu * b, Q)
                nonsingleton = np.maximum(0, above(z0) - Q - z0)
                gain = (
                    dmin * em // Q
                    + mu * integral(np.maximum(0, levels[i] * inc // Q - dmin)) // Q
                )
                rows.append((select, nonsingleton, levels[i], gain))
            for lo, hi in cases():
                inside0 = multi_in + integral(lo * single // Q) * mu // Q
                prev, den, num = 0, 0, 0
                ratio = 64 * Q
                for select, nonsingleton, u, gain in rows:
                    field = hi * select
                    b = ceil(int(field.sum()), len(field)) - integral(field)
                    mass = np.maximum(prev, nonsingleton + ceil(mu * b, Q))
                    den += (mass - prev) * u
                    num += (mass - prev) * gain
                    prev = mass
                    ratio = np.minimum(
                        ratio, (inside0 + num // Q) * Q // np.maximum(1, ceil(den, Q))
                    )
                rates = np.minimum(rates, odds(ratio))
            return rates

        def update(oldh, oldt, last=False, use_pair=True, n_int=16, record=False):
            def message(side, heading, upstream):
                rates = []
                for bits in range(1 << len(side)):
                    fl = tuple(s for j, s in enumerate(side) if bits & (1 << j))
                    g = rotate(oldh, heading) if upstream else np.full_like(al, Q)
                    for s in side:
                        if s not in fl:
                            g = g * rotate(oldt, s) // Q
                    single, dmin, tests = prepare(fl)
                    extra = interior(g, single, dmin, n_int=n_int)
                    bound = 64 * Q
                    for num, den in tests:
                        bound = np.minimum(bound, (extra + num) * Q // den)
                    r_fl = odds(bound)
                    if use_pair and upstream and fl in ((-1, 1), (1,), (-1,)):
                        r_fl = strengthen(fl, g, bound, extra)
                    if turn == 6 and upstream:
                        profiles.append((r_fl, miss_bound(g, single, fl)))
                    if record and fl in ((), (2,), (4,)):
                        complement = tuple(c for c in side if c not in fl)
                        adj = fifo_bound(fl, complement, oldt, extra, single)
                        r_fl = np.maximum(r_fl, adj)
                    if record:
                        side_profiles.append(
                            (rotate(r_fl, 3), rotate(miss_bound(g, single, fl), 3))
                        )
                    rates.append(r_fl)
                return np.minimum.reduce(rates)

            if last:
                return oldh, rotate(message([2, 3, 4], 3, False), 3)
            incoming = np.minimum.reduce(
                [
                    message([j for j in (i - 1, i, i + 1) if j], i, True)
                    for i in (0, 1, -1)
                ]
            )
            return np.maximum(oldh, np.minimum(cap, incoming)), oldt

        # Side cuts have ordinary descendants. Every restart forms a separate tree.
        for turn in range(7):
            t = np.maximum(t, update(h, t, True, n_int=(16 if turn >= 5 else 6))[1])
        cap, root_checks = restart_laws(m, root_mass, al, au, t, integral)
        h = np.minimum(h, cap)
        for turn in range(7):
            h, t = update(
                h, t, False, use_pair=(turn >= 3), n_int=(16 if turn >= 5 else 6)
            )
        # FIFO exploration. The side component at the parent has at
        # most one generation of already tested children.
        fresh = (Q - exp[mu * al // Q] - 2) * Q // (Q - exp[mu])
        assert 0 < fresh.min() and fresh.max() <= Q
        t = np.maximum(t, update(h, fresh, True, record=True)[1])
        side_profiles.append((np.full_like(h, Q), np.zeros_like(h)))
        anchored.clear()
        gc.collect()
        profiles.append((cap, np.zeros_like(h)))
        assert len(two) == 2 and len(profiles) == 13 and len(side_profiles) == 9
        return (h, t, profiles, side_profiles), root_checks, two

    def test(m, w, al, au, mess, w1, subdata, selection=None, containment=0):
        """Test (2) on the specified histories with the signed fields of Section 7.

        Selection is True for the straight two-failure history, False for
        its complement, and None for all twelve histories.
        """
        minimum = 10**10
        h, t, profiles, side_profiles = mess
        checked = 0
        M = len(w)
        assert h.min() >= 0 and t.min() >= 0 and h.max() <= Q and t.max() <= Q
        assert w.min() > -(Q // 10) and w.max() < (Q // 10)
        assert w1.min() > -(Q // 10) and np.all(w1 <= w[subdata[0]])
        # W has scale Q. Credits and residuals have scale Q*S = 10**9.
        S = 250
        outside = operator(m, False)
        good = np.maximum(-w, 0)

        def avg(x):
            return int(x.sum()) // M

        # Integrate the maximum on nonempty good lists using the last occupied label.
        g = np.argsort(good, kind="stable")
        g = g[good[g] > 0]
        mass = plus(mu * np.arange(len(g), dtype=np.int64) // M)
        credit = avg(good[g] * mass) * S // Q  # scaled W
        credit = credit * mu // Q
        assert 0 < credit < 10**9

        # Nonsingleton terms in the integral of the maximum on a missed set.
        def missed_tail(f, amount, mean):
            # The pointwise maximum dominates the average. Integrate the
            # layerwise surplus over that average for counts 2, 3 and 4.
            x = mu * amount // Q
            v = (
                x // 2
                + (x * x // Q) // 6
                + ((x * x // Q) * x // Q) // 24
                + (((x * x // Q) * x // Q) * x // Q) // 120
                + ((((x * x // Q) * x // Q) * x // Q) * x // Q) // 720
            )
            val = mean * v // Q
            high = int(f.max())
            left = 0
            previous = amount
            levels = [lev * high // 48 for lev in range(1, 49)]
            for right, above in zip(levels, level_masses(outside, f, levels)):
                if right == left:
                    continue
                below = np.maximum(0, amount - previous - 1)
                y = mu * below // Q
                h = Q // 2 + (x + y) // 6 + ((x * x + x * y + y * y) // Q) // 24
                val += (right - left) * (above * y // Q * h // Q) // Q
                previous = above
                left = right
            return val

        # Upper mass for the measure weighted by the maximum score on a list.
        def score_mass(f, tail):
            rank = np.sort(f)
            count = len(rank)
            x = mu * np.arange(count, dtype=np.int64) // M
            mass = ceil(Q * Q, int(exp[ceil(mu * count, M)])) - plus(x)
            if tail:
                mass -= mu * np.arange(count, 0, -1, dtype=np.int64) // M
            return ceil(int(np.diff(rank, prepend=0) @ mass), Q)

        def moments(first, weight):
            if first == 0:
                return 0
            assert weight > 0
            term = first
            out = first
            for k in range(2, 7):
                term = term * first // (k * weight)
                out += term
            return out

        full_weight = score_mass(S * good[g], False)
        bad_mean = mu * int((w >= 0).sum())
        multi_weight = ceil(Q * Q, int(exp[ceil(bad_mean, M)])) - Q - bad_mean // M
        mixed_weight = ceil(full_weight * multi_weight, Q)
        amountj = {}
        bonus = {}
        multis = {}
        missgood, missbad = {}, {}

        # Normalized average on far cell triangles certified missed.
        def missed_by(f, j):
            return rotate(outside(rotate(f, 3 - j)), 3)

        for j in [-2, -1, 1, 2]:
            # missing target weighted by good, Y to left given target on right
            f = rotate(good * S, -j)
            missed = rotate(outside(rotate(f, 3)), 3)
            amount = rotate(outside(rotate((f > 0).astype(np.int64) * Q, 3)), 3)
            # (exp(a)-1)/a >= 1+a/2+a^2/6
            amountj[j] = amount
            a = mu * amount // Q
            contrib = missed * (Q + a // 2 + a * a // (6 * Q)) // Q
            if abs(j) == 1:
                contrib = np.maximum(contrib, missed + missed_tail(f, amount, missed))
            bonus[j] = rotate(outside(contrib), j)
            missgood[j] = contrib
            ab = missed_by((w >= 0).astype(np.int64) * Q, j) * mu // Q
            ab2 = ab * ab // Q
            ab3 = ab2 * ab // Q
            missbad[j] = ab // 2 + ab2 // 6 + ab3 // 24 + (ab3 * ab // Q) // 120
            a2_m = a * a // Q
            a3_m = a2_m * a // Q
            multis[j] = a // 2 + a2_m // 6 + a3_m // 24 + (a3_m * a // Q) // 120
        maxima = {}

        def rank_score(incoming, heading):
            # Conditional on a specified highest-ranked good point,
            # lower ranks remain independent Poisson counts.
            key = incoming, heading
            if key not in maxima:
                arr = rotate(h if incoming else t, heading)[g]
                best = arr.copy()
                prev = 0
                for step in range(1, 65):
                    v = step * Q // 64
                    occupied = arr >= v
                    earlier = np.cumsum(occupied) - occupied
                    prob = np.maximum(0, Q - exp[mu * earlier // M] - 2)
                    best += np.maximum(0, v - np.maximum(prev, arr)) * prob // Q
                    prev = v
                assert (best <= Q).all()
                maxima[key] = best
            return maxima[key]

        for i in [0, 1, -1]:
            sides = [z + i for z in [-1, 0, 1] if z + i != 0]
            for fl in [sides, sides[:1], sides[1:], []]:
                straight = i == 0 and len(fl) == 2
                if selection is not None and straight != selection:
                    continue
                D = (
                    exp[
                        mu
                        * sum([rotate(al, x) for x in fl], np.zeros(M, dtype=np.int64))
                        // Q
                    ]
                    + 2
                )
                Dl = exp[
                    ceil(
                        mu
                        * sum([rotate(au, x) for x in fl], np.zeros(M, dtype=np.int64)),
                        Q,
                    )
                ]
                Dmin = exp[mu * len(fl)]
                r = ceil(w * S * D, Q) - credit * Dmin // Q
                # multi bad via min r
                residual = np.sort(r[r > 0])[::-1]

                # Layer cake for the minimum positive residual.
                def aggregate(a):
                    z = np.diff(a, prepend=0)
                    return int(
                        z
                        @ (
                            ceil(
                                Q * Q,
                                exp[
                                    ceil(
                                        mu * np.arange(len(a), 0, -1, dtype=np.int64), M
                                    )
                                ],
                            )
                            - Q
                        )
                    )

                total = aggregate(residual[::-1]) if len(residual) else 0
                q = rotate(h, i)
                for c in sides:
                    if c not in fl:
                        q = q * rotate(t, c) // Q
                if fl and (w >= 0).any():
                    # Retain both side savings with a product correction.
                    order = np.argsort(-r, kind="stable")
                    order = order[w[order] >= 0]
                    joint = []
                    cut = np.zeros(len(order), dtype=np.int64)
                    for j in fl:
                        reached = rotate(al, j)[order]
                        savings = np.zeros_like(cut)
                        for v in range(1, 65):
                            left = (v - 1) * Q // 64
                            right = v * Q // 64
                            mask = reached >= right
                            number = np.cumsum(mask) - mask
                            prob = np.maximum(0, Q - exp[mu * number // M] - 2)
                            step = exp[ceil(mu * np.maximum(0, left - reached), Q)]
                            step -= exp[mu * np.maximum(0, right - reached) // Q] + 2
                            savings += prob * np.maximum(0, step) // Q
                        floor = exp[ceil(mu * (Q - reached), Q)]
                        joint.append((savings, floor))
                        cut = np.maximum(cut, savings)
                    if len(joint) == 2:
                        (a1, b1), (a2, b2) = joint
                        cut = np.maximum(a1 + b1 * a2 // Q, a2 + b2 * a1 // Q)
                        cut = np.minimum(Q, cut)
                    assert (cut <= Q).all()
                    rr = plus(mu * np.arange(len(order), dtype=np.int64) // M)
                    coeff = (
                        np.maximum(0, r[order])
                        + (np.minimum(0, r[order]) + credit * Dmin // Q) * q[order] // Q
                    )
                    assert (coeff >= 0).all()
                    saved = avg(coeff * cut // Q * rr // Q) * mu
                    total -= saved
                # singleton correction
                extra = sum([bonus[x] for x in fl], np.zeros(M, dtype=np.int64))
                add = extra * mu // Q * mu // Q
                assert 0 <= add.min() and add.max() < 10**9
                fac = np.maximum(credit, add)
                slope = add * Q // fac
                add = plus(slope) * (add + (Q - slope) * credit // Q) // Q - credit
                add = np.maximum(0, add)
                total -= avg(np.minimum(np.maximum(0, r), Dmin * add // Q)) * mu
                # Integrate negative residuals on nonempty bad configurations.
                bad = w >= 0
                rebate = np.sort((np.maximum(-r[bad], 0) * q[bad]) // Q)
                weights = plus(mu * np.arange(len(rebate), dtype=np.int64) // M)
                total -= avg(rebate * weights // Q) * mu
                saving = np.maximum(0, Dmin * add // Q - np.maximum(0, r))
                total -= avg((saving * q // Q)[bad]) * mu
                # Mixed lists with two or more bad points. Both groups
                # can miss the same target. The weight q remains valid
                # independent of the residual sign after the insertion.
                mixed = 0
                for j in fl:
                    mq = missed_by(q * bad, j)
                    shared = (missgood[j] * mq // Q) * missbad[j] // Q
                    mixed += avg(shared)
                mixed = mixed * mu // Q * mu // Q * mu // Q
                strengthened = moments(mixed, mixed_weight)
                total -= strengthened * Dmin
                # The exact singleton-parent correction also reduces positive residuals.
                parent, lower, upper = subdata
                low = sum((rotate(lower, c) for c in fl), np.zeros_like(w1))
                high = sum((rotate(upper, c) for c in fl), np.zeros_like(w1))
                Dhi = exp[mu * low // Q] + 2
                Dlo = exp[ceil(mu * high, Q)]
                term = w * np.where(w >= 0, D, Dl)
                fine = w1 * np.where(w1 >= 0, Dhi, Dlo)
                benefit = (term[parent] - fine) * S // Q
                assert benefit.min() >= 0
                above = np.maximum(0, r - Dmin * add // Q)[parent]
                first = np.minimum(benefit, above)
                total -= (
                    int((first + (benefit - first) * q[parent] // Q).sum()) // len(w1)
                ) * mu
                # good only, singleton plus tail
                effective = rank_score(True, i)
                for c in sides:
                    if c not in fl:
                        effective = effective * rank_score(False, c) // Q
                assert (effective >= q[g]).all()
                base = mass * Dmin // Q * effective // Q
                base += (Dl[g] - Dmin) * q[g] // Q
                neg = avg(good[g] * base) * S * mu // Q
                # In the good-only tail, integrate the first extra power of
                # missed area with the average of the nonnegative point scores.
                first_order = 0
                weighted_good = good * S * q // Q
                for j in fl:
                    part = rotate(weighted_good, -j)
                    missed = rotate(outside(rotate(part, 3)), 3)
                    amount = amountj[j]
                    tail = missed * multis[j] // Q
                    if i == 0 and len(fl) == 2:
                        tail = np.maximum(tail, missed_tail(part, amount, missed))
                    gain = avg(tail)
                    gain = gain * mu // Q * mu // Q
                    first_order += gain
                higher = moments(first_order, score_mass(weighted_good[g], True))
                neg += higher * Dmin
                if (i == 0 and len(fl) == 2) or (len(fl) == 1 and abs(fl[0]) == 1):
                    # On the one-point part only, keep a single upstream history
                    # through the whole integral before taking the worst case.
                    adjusted = np.where(
                        bad[parent],
                        (r - Dmin * add // Q)[parent] - benefit,
                        ceil(S * fine, Q),
                    )
                    # The last factor is 1 for an untested side or a seed.
                    # Group the exact singleton coefficients by parent triangle.
                    pos, minus = np.zeros_like(h), np.zeros_like(h)
                    np.add.at(pos, parent, np.maximum(0, adjusted))
                    np.add.at(minus, parent, np.maximum(0, -adjusted))
                    assert max(pos.max(), minus.max()) < 10**11
                    slots = [c for c in sides if c not in fl]
                    choices = [(Q, 0)]
                    if slots:
                        (c,) = slots
                        choices = [
                            (np.maximum(rotate(lb, c), rotate(t, c)), rotate(miss, c))
                            for lb, miss in side_profiles
                        ]
                    least = 10**10
                    for lb, missing in profiles:
                        pinned = rotate(np.maximum(h, lb), i)
                        unhit = rotate(missing, i)
                        for other, absent in choices:
                            extra = pinned * other // Q - q
                            lost = unhit + (Q - unhit) * absent // Q
                            assert (extra >= 0).all() and (lost <= Q).all()
                            inc = int(((minus * extra + pos * lost) // Q).sum()) // len(
                                w1
                            )
                            least = min(least, inc)
                    neg += least * mu
                    if selection is True or (
                        selection is False and fl == [-1] and i in (-1, 0)
                    ):
                        neg += containment
                log("history", i, fl, "gap", (neg - total) // Q)
                assert neg > total, (i, fl, neg, total)
                checked += 1
                minimum = min(minimum, (neg - total) // Q)
        assert checked == (12 if selection is None else (1 if selection else 11))
        return minimum

    return upper()


if __name__ == "__main__":
    lo = Fraction(3849, 5000)
    assert 27 * lo**2 < 16
    hi = upper_bound()
    print(json.dumps({"interval": [str(lo), str(hi)]}))
