# SPDX-License-Identifier: Apache-2.0
"""A two-sided interval for the cubic-ice configuration constant.

Modified by flash631. The upper calculation uses a quadratic trial grid,
a nonuniform byte grid for signed differences and a sparse last product.
The lower calculation counts chord crossings, checks weights on double
occurrence words, joins paths by their heights and uses a weighted
independence-polynomial bound. See README.md for proofs and sources.

Upper transfer adapted from ururk #377633, revision
15265b558813dc57a01e42f4dbc92e355f8bae7c. That revision introduced the
two signed grids and backwards widening. It draws on the tiled products
of n8butcher-debug #373490 (57a2229335e5c83ce45da9f8c0138ce51af4c5b9)
and the shared buffer and iterated signed tests of green87945 #371392
(83dbbebeee5c34c072b8841beb87354c25ac418f). Earlier attributions include
nvgo555 #335260, magnusbjorklof #323656, Smart-turtle #301246, rongou
#295892, TheBeems #270725, jaykobdetar #268281, rough93 #250873 and
SimonkingCat #240850.

The lattice, short-path and cut routines adapt Alex-Bouchet #379743
(6972cf8f8787ffcb3f8d20661edece313470b6f0), building on rough93 #250873
(94898a2cc2e16982870baeb5b5e620edf2543157), ipt01titus #248836 and the
census in #240691. All these adaptations are under Apache-2.0.
"""

import json
import os
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import comb, prod

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
import numpy as np

start = time.monotonic()


def check(x):
    if not x:
        raise ArithmeticError("failed ice certificate")


B = 9
A = 4
K = (3 * B + A + 2) // 2
N = 1 << A
C = [comb(B, p) for p in range(B + 1)]


@lru_cache(None)
def short(s):
    return [(i, z) for i in range(N) for z in range(3) if i.bit_count() + z == s]


@lru_cache(None)
def words(p, bits=B):
    return [j for j in range(1 << bits) if j.bit_count() == p]


def adj(i, z, j, bits=B):
    x = i >> (A - 1)
    y = j >> (bits - 1)
    for e in (0, 1):
        for Y in (0, 1):
            X = y + z - e - Y
            if 0 <= X <= 1 and 0 <= z - Y <= 1:
                yield (2 * i + X) % N, x + e, (2 * j + Y) % (1 << bits)


class Local:
    def __init__(self, r, bits):
        self.bits = bits
        base = []
        self.sl = {}
        for p in range(bits + 1):
            t = len(base)
            base.extend((i, z, j) for i, z in short(r - p) for j in words(p, bits))
            if len(base) > t:
                self.sl[p] = slice(t, len(base))
        self.n = len(base)
        index = {s: k for k, s in enumerate(base)}
        check(len(index) == self.n)
        passthrough, chain, cross = [], [], []
        for i, z, j in base:
            x, y = i >> (A - 1), j >> (bits - 1)
            a = i % (1 << (A - 1))
            b = j % (1 << (bits - 1))
            m = x + y + z
            # List each group with fixed (a,b,m) just once.
            if (x, y) != (int(m == 4), int(m >= 3)):
                continue

            def pair(h, k, X, Y, a=a, b=b, m=m):
                row = index[h << (A - 1) | a, m - h - k, k << (bits - 1) | b]
                col = index[2 * a + X, m - X - Y, 2 * b + Y]
                return row, col

            if m in (0, 4):
                passthrough.append(pair(x, y, x, y))
            elif m in (1, 3):
                d = int(m == 3)
                chain.append(
                    (
                        pair(1 - d, d, d, d),
                        pair(d, 1 - d, 1 - d, d),
                        pair(d, d, d, 1 - d),
                    )
                )
            else:
                cross.append(
                    (
                        pair(0, 0, 1, 1),
                        pair(1, 0, 0, 1),
                        pair(0, 1, 1, 0),
                        pair(1, 1, 0, 0),
                    )
                )
        io = passthrough + [
            p for group in (chain, cross) for part in zip(*group) for p in part
        ]
        rows = [r for r, c in io]
        cols = [c for r, c in io]
        check(sorted(rows) == sorted(cols) == list(range(self.n)))
        self.first = np.array(cols, np.intp)
        self.back = np.argsort(rows)
        self.next_order = self.back[self.first]
        q = len(passthrough)
        h = len(chain)
        t = q + 3 * h
        k = len(cross)
        self.ops = [
            (q + h, q, h),
            (q + 2 * h, q + h, h),
            (t, t + k, k),
            (t + 3 * k, t + 2 * k, k),
            (t + 2 * k, t, k),
            (t + k, t + 3 * k, k),
        ]
        # Validate this factorization of **one** step by tracing column lists.
        inputs = [[c] for c in cols]
        for dst, src, length in self.ops:
            check(abs(dst - src) >= length)
            for b in range(length):
                inputs[dst + b].extend(inputs[src + b])
        for row, cs in zip(rows, inputs):
            expected = [index[s] for s in adj(*base[row], bits)]
            check(1 <= len(cs) <= 3 and sorted(cs) == sorted(expected))

    def multiply(self, u):
        check(u.ndim == 2 and u.shape[0] == self.n and u.size <= CAP)
        x, y = [v[: u.size].reshape(u.shape) for v in work(u.dtype)]
        for step in range(self.bits):
            order = self.next_order if step else self.first
            np.take(x if step else u, order, axis=0, out=y, mode="clip")
            for dst, src, length in self.ops:
                y[dst : dst + length] += y[src : src + length]
            x, y = y, x
        np.take(x, self.back, axis=0, out=u, mode="clip")


CAP = 660000


@lru_cache(None)
def work(dtype):
    return [np.empty(CAP, dtype) for _ in range(2)]


@lru_cache(None)
def loc(r, bits=B):
    return Local(r, bits)


# An integer code c represents 128 c^2. A constant seed is sufficient.
# The floor in the decoder makes even an unused code 0 strictly positive.
SEED = 23170
INT = 128 * np.maximum(np.arange(65536, dtype=np.uint64), 4) ** 2
check(INT.dtype == np.uint64 and int(INT.min()) >= 1024 and int(INT.max()) < 1 << 40)


ORDER = (5, 0, 1, 2, 6, 3, 4, 7, 8, 9)


def layout():
    return {
        (i, j, k): (len(short(K - i - j - k)), C[i], C[j], C[k])
        for i, j, k in product(range(B + 1), repeat=3)
        if short(K - i - j - k)
    }


def allocate():
    check(sorted(ORDER) == list(range(B + 1)))
    shape = layout()
    n = sum(prod(v) for v in shape.values())
    check(n == sum(comb(A + 3 * B, K - z) for z in range(3)))
    check(n == 866262915)

    # Endpoints of live trial storage and of the one-byte destination.
    def lost(key):
        return max(ORDER.index(key[0]), ORDER.index(key[1]))

    extra = 0
    for t in range(B + 1):
        written = sum(prod(v) for k, v in shape.items() if ORDER.index(k[2]) <= t)
        free = sum(2 * prod(v) for k, v in shape.items() if lost(k) < t)
        extra = max(extra, written - free)
    check(extra % 2 == 0)
    arena = np.empty(extra + 2 * n, np.uint8)
    tail = extra
    grid = {}
    for key in sorted(shape, key=lost):
        end = tail + 2 * prod(shape[key])
        grid[key] = arena[tail:end].view(np.uint16).reshape(shape[key])
        tail = end
    check(tail == arena.size)
    arena[extra:].view(np.uint16).fill(SEED)
    return arena, grid, n, extra


def batches(f, grid, size):
    for i in range(B + 1):
        for j in range(B + 1):
            r = K - i - j
            if r < 0 or r > A + 2 + B:
                continue
            block = loc(r)
            step = max(1, size // C[j])
            tiles = {}
            for p in block.sl:
                b = [i, j]
                b.insert(f, p)
                v = grid[tuple(b)].transpose(
                    0, f + 1, *[v for v in range(1, 4) if v != f + 1]
                )
                check(v.shape[1:] == (C[p], C[i], C[j]))
                tiles[p] = v
            for lo in range(0, C[i], step):
                hi = min(C[i], lo + step)
                yield block, i, j, lo, hi, tiles


def say(*x):
    print(round(time.monotonic() - start, 2), *x, file=sys.stderr, flush=True)


def propose(grid, laps):
    scale = np.float32(1 / 1.51021136**18)
    codes = np.empty(CAP, np.uint16)
    floats = np.empty(CAP, np.float32)
    for lap in range(1, laps + 1):
        for f in (2, 1, 0):
            # A spectator pair never interacts with another spectator pair.
            # Keep the two working arrays for the nine steps in cache.
            # Initially all codes are equal. After the first product the
            # output depends on the active word and the short state, but
            # within each tile is constant in both spectator ranks. After
            # the second it is still constant in the first rank alone.
            # Compute one representative for each repeated column.
            first = lap == 1 and f == 2
            repeated = lap == 1 and f != 0
            for block, i, j, lo, hi, tiles in batches(f, grid, 45):
                if repeated:
                    if lo != 0:
                        continue
                    hi = 1
                last = 1 if first else C[j]
                for begin in range(0, last, 42):
                    end = min(last, begin + 42)
                    width = (hi - lo) * (end - begin)
                    n = block.n * width
                    u = floats[:n].reshape(block.n, width)
                    out = codes[:n].reshape(block.n, width)
                    for p, sl in block.sl.items():
                        src = tiles[p][:, :, lo:hi, begin:end]
                        u[sl].reshape(src.shape)[:] = src
                    np.square(u, out=u)
                    block.multiply(u)
                    u *= scale
                    np.sqrt(u, out=u)
                    u += np.float32(0.5)
                    np.clip(u, 4, 65535, out=u)
                    out[:] = u
                    for p, sl in block.sl.items():
                        dst = tiles[p][
                            :,
                            :,
                            lo : C[i] if repeated else hi,
                            begin : C[j] if first else end,
                        ]
                        dst[:] = out[sl].reshape(*dst.shape[:2], hi - lo, end - begin)
        say("proposal pass", lap)
    work.cache_clear()


MASK = (1 << 64) - 1


def fixed_word(grid, j, rank):
    temp = {}
    for p in range(B + 1):
        r = K - j - p
        if not 0 <= r <= A + B + 2:
            continue
        block = loc(r)
        u = np.empty((block.n, C[p]), np.uint64)
        for i, sl in block.sl.items():
            view = grid[j, p, i][:, rank, :, :].transpose(0, 2, 1)
            u[sl].reshape(view.shape)[:] = INT.take(view, mode="clip")
        block.multiply(u)
        check(int(u.max()) <= MASK // (3**B))
        for i, sl in block.sl.items():
            temp[p, i] = u[sl].reshape(-1, C[i], C[p]).transpose(0, 2, 1)
    for i in range(B + 1):
        r = K - j - i
        if not 0 <= r <= A + B + 2:
            continue
        block = loc(r)
        u = np.empty((block.n, C[i]), np.uint64)
        t = np.empty_like(u)
        for p, sl in block.sl.items():
            view = grid[i, j, p][:, :, rank, :].transpose(0, 2, 1)
            t[sl].reshape(view.shape)[:] = INT.take(view, mode="clip")
            u[sl].reshape(view.shape)[:] = temp[p, i]
        block.multiply(t)
        block.multiply(u)
        yield i, block, u, t


# Rationally spaced levels below, including an explicit negative guard.
# A float is only a bin hint. All inequalities are checked on integers.
def levels8():
    q = [i * 1800000000000 // (240 - i) for i in range(1, 87)]
    for i in range(1, 42):
        q.append(q[85] + (i * 2250000000000) // (43 - i))
    return np.array([-(1 << 48)] + [-v for v in q[::-1]] + [0] + q, np.int64)


values = levels8()


check(np.all(values[:-1] < values[1:]))
check(len(values) == 256 and all(abs(int(x)) * 3**B < 1 << 63 for x in values))


# The upper half-word of a binary32 value is only a lookup hint.
# If needed retreat by one bin, then verify every inequality with int64.
hint = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
hint[~np.isfinite(hint)] = 0
lookup = np.searchsorted(values, hint.astype(np.float64), side="right") - 1
lookup = np.clip(lookup, 0, 255).astype(np.uint8)


def down(diff):
    bits = diff.astype(np.float32).view(np.uint32) >> 16
    code = lookup.take(bits, mode="clip")
    retreat = values.take(code, mode="clip") > diff
    check(not np.any(retreat & (code == 0)))
    code -= retreat
    check(np.all(values.take(code, mode="clip") <= diff))
    return code


def margin(t, u, P):
    check(0 < P < 1 << 31)
    check(int(t.max()) * ((P >> 20) + 1) < 1 << 63 and int(u.max()) < 1 << 63)
    v = (t & 0xFFFFFFFF) * P
    v >>= 20
    v += (t >> 32) * (P << 12)
    return down(v.view(np.int64) - u.view(np.int64))


def subtract(arena, grid, n, free, P):
    shape = layout()
    residual = {}
    used = 0
    for j in ORDER:
        for key, dims in shape.items():
            if key[2] != j:
                continue
            end = used + prod(dims)
            check(end <= free)
            # The fixed rank selects a contiguous slab. Preserve the
            # original logical axis order for all products and checks.
            raw = arena[used:end].reshape((dims[3], *dims[:3]))
            residual[key] = raw.transpose(1, 2, 3, 0)
            check(residual[key].shape == dims)
            used = end
        for rank in range(C[j]):
            for i, block, u, t in fixed_word(grid, j, rank):
                diff = margin(t, u, P)
                for p, sl in block.sl.items():
                    dst = residual[p, i, j][:, :, :, rank]
                    dst[:] = diff[sl].reshape(dst.shape)
                del diff, u, t
        # Only reads with the fixed word in position 0 or 1, never 2.
        for key in list(grid):
            if max(ORDER.index(key[0]), ORDER.index(key[1])) == ORDER.index(j):
                free += grid.pop(key).nbytes
        say("population", j, "residual rows", used)
    check(used == n and not grid and free == arena.size)
    work.cache_clear()
    return widen(arena, residual, n)


def widen(arena, residual, n):
    # Read from the back so that widening can only overwrite retired bytes.
    check(2 * n <= arena.size)
    wide = arena[: 2 * n].view(np.uint16)
    end = n
    while end:
        first = max(0, end - 1000000)
        wide[first:end] = arena[first:end].copy()
        end = first
    start = 0
    for key, tile in residual.items():
        m, i, j, k = tile.shape
        stop = start + tile.size
        raw = wide[start:stop].reshape(k, m, i, j)
        residual[key] = raw.transpose(1, 2, 3, 0)
        check(residual[key].shape == tile.shape)
        start = stop
    check(start == n)
    return residual


# The upper 16 bits of binary32 index an integer decoder. Only the
# verified bounds on the table and the pointwise comparisons matter.
fine = np.clip(hint, -(1 << 48), 1 << 48).astype(np.int64)
check(len(fine) == 65536 and max(abs(int(x)) for x in fine) * 3**B < 1 << 63)


def encode(u):
    code = (u.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    retreat = fine.take(code, mode="clip") > u
    # Negative encodings increase with absolute value.
    code += ((code >> 14 & 2) - np.uint16(1)) * retreat
    check(np.all(fine.take(code, mode="clip") <= u))
    return code


def gather(block, j, lo, hi, tiles):
    idx = np.empty((block.n, (hi - lo) * C[j]), np.uint16)
    for p, sl in block.sl.items():
        view = tiles[p][:, :, lo:hi, :]
        idx[sl].reshape(view.shape)[:] = view
    return idx


def last_block(axis, grid, n):
    # Test only columns that can contain a negative number. An omitted
    # column is nonnegative and the local matrix preserves that property.
    count = 0
    check(np.all(fine[:32768] >= 0))
    for block, i, j, lo, hi, tiles in batches(axis, grid, 134):
        idx = gather(block, j, lo, hi, tiles)
        count += idx.size
        suspect = np.any(idx >= 32768, axis=0)
        if np.any(suspect):
            u = fine.take(np.ascontiguousarray(idx[:, suspect]), mode="clip")
            block.multiply(u)
            if int(u.min()) < 0:
                return False
    check(count == n)
    say("nonnegative across", count, "rows")
    return True


def propagate(residual, n, blocks):
    rotated = {
        (k, i, j): tile.transpose(0, 3, 1, 2) for (i, j, k), tile in residual.items()
    }
    negatives = n
    for step in range(blocks):
        f = 2 - step % 3
        view_grid, axis = (residual, 2) if f == 2 else (rotated, f + 1)
        if step and negatives <= 500000 and last_block(axis, view_grid, n):
            return
        worst = 1 << 63
        count = negatives = 0
        for block, i, j, lo, hi, tiles in batches(axis, view_grid, 134):
            idx = gather(block, j, lo, hi, tiles)
            if step == 0:
                check(int(idx.max()) < 256)
            table = values if step == 0 else fine
            u = table.take(idx, mode="clip")
            block.multiply(u)
            count += u.size
            worst = min(worst, int(u.min()))
            negatives += int(np.count_nonzero(u < 0))
            if step + 1 < blocks:
                u >>= 11
                code = encode(u)
                for p, sl in block.sl.items():
                    view = tiles[p][:, :, lo:hi, :]
                    view[:] = code[sl].reshape(view.shape)
        say("blocks", step + 1, "minimum", worst, "negative rows", negatives)
        check(count == n)
        if worst >= 0:
            return
    check(worst >= 0)


def upper():
    bound = "1.510211349999"
    rate = 1750971395
    check(Fraction(rate, 1 << 20) <= Fraction(bound) ** 18)
    arena, grid, n, free = allocate()
    propose(grid, 15)
    residual = subtract(arena, grid, n, free, rate)
    propagate(residual, n, 10)
    work.cache_clear()
    loc.cache_clear()
    return bound


LIMIT = 30


def diamond_ball(radius):
    # The A and B sublattices have coordinate sum 0 and 1, respectively.
    coords = [(0, 0, 0, 0)]
    index = {coords[0]: 0}
    neighbors = []
    for v in coords:
        sign = 1 - 2 * sum(v)
        row = []
        for i in range(4):
            w = tuple(x + (sign if i == k else 0) for k, x in enumerate(v))
            if sum(map(abs, w)) > radius:
                continue
            if w not in index:
                index[w] = len(coords)
                coords.append(w)
            u = index[w]
            # An edge is named by its A endpoint and coordinate direction.
            edge = 4 * (index[v] if sign == 1 else u) + i
            row.append((u, edge))
        neighbors.append(row)
    return coords, neighbors


def target_table(coords, neighbors, dest):
    distances = [sum(abs(a - b) for a, b in zip(v, coords[dest])) for v in coords]
    # Store only edges that can still reach the chosen endpoint in time.
    return [
        [
            [(w, e) for w, e in row if e not in (0, 1) and distances[w] < r]
            for row in neighbors
        ]
        for r in range(LIMIT // 2)
    ]


def half_paths(table, mid, steps):
    vertices, bonds, used = [mid], [], set()

    def visit(v, r):
        if r == 0:
            yield tuple(vertices), tuple(bonds)
            return
        for w, e in table[r][v]:
            if e in used:
                continue
            vertices.append(w)
            bonds.append(e)
            used.add(e)
            yield from visit(w, r - 1)
            used.remove(e)
            bonds.pop()
            vertices.pop()

    yield from visit(mid, steps)


def path_masks(paths):
    # Index the right halves by edges, sites, repeat counts and cuts
    # made by the second visit to the root, when present.
    vertices, bonds, repeated, across, tail = (defaultdict(list) for _ in range(5))
    for i, (vs, es) in enumerate(paths):
        seen = set(vs)
        repeated[len(vs) - len(seen)].append(i)
        for v in seen:
            vertices[v].append(i)
        for e in es:
            bonds[e].append(i)
        if 0 in seen:
            p = vs.index(0)
            suffix = set(vs[p + 1 :])
            across[len(suffix.intersection(vs[:p]))].append(i)
            for v in suffix:
                tail[v].append(i)

    def pack(rows):
        bits = bytearray(rows[-1] // 8 + 1)
        for i in rows:
            bits[i // 8] |= 1 << (i % 8)
        return int.from_bytes(bits, "little")

    return [
        {k: pack(rows) for k, rows in d.items()}
        for d in (vertices, bonds, repeated, across, tail)
    ]


def add_hits(bins, mask):
    carry = 0
    for k, group in enumerate(bins):
        hits = group & mask
        bins[k] = (group ^ hits) | carry
        carry = hits
    if carry:
        bins.append(carry)


def count_at_midpoint(mid, steps, left, right):
    rv, re, repeat, cross, tail = path_masks(half_paths(right, mid, steps))
    if not repeat:
        return Counter(), Counter()
    totals, through = Counter(), Counter()
    at_root = rv.get(0, 0)
    init = [repeat.get(k, 0) for k in range(max(repeat) + 1)]
    other = [cross.get(k, 0) for k in range(max(cross, default=-1) + 1)]
    if mid:
        add_hits(init, at_root)
    for vs, es in half_paths(left, mid, steps):
        forbidden = 0
        for e in es:
            forbidden |= re.get(e, 0)
        valid = ~forbidden
        hist = [mask & valid for mask in init]
        seen = set(vs)
        base = len(vs) - len(seen) + int(0 in seen)
        seen.remove(mid)
        for v in seen:
            mask = rv.get(v, 0)
            if mask:
                add_hits(hist, mask)
        for k, mask in enumerate(hist):
            if mask:
                totals[base + k] += mask.bit_count()
        # At a repeated root the two occurrences split the tour into arcs.
        # A second repeated vertex interlaces the root precisely if it
        # occurs in both arcs.
        if 0 in vs:
            p = vs.index(0)
            short_side = set(vs[p + 1 :])
            on_both = len(short_side.intersection(vs[:p]))
            short_side.discard(mid)
            bins = [valid]
            for v in short_side:
                mask = rv.get(v, 0)
                if mask:
                    add_hits(bins, mask)
        elif at_root & valid:
            on_both = 0
            bins = [mask & valid for mask in other]
            for v in seen:
                mask = tail.get(v, 0)
                if mask:
                    add_hits(bins, mask)
        else:
            continue
        for k, mask in enumerate(hist):
            if mask:
                for r, h in enumerate(bins):
                    count = (h & mask).bit_count()
                    if count:
                        through[base + k, on_both + r] += count
    return totals, through


def trail_census(coords, neighbors):
    start, end = neighbors[0][0][0], neighbors[0][1][0]
    left = target_table(coords, neighbors, start)
    right = target_table(coords, neighbors, end)
    perms = [p + q for p in permutations((0, 1)) for q in permutations((2, 3))]
    reps = []
    for mid, v in enumerate(coords):
        orbit = {tuple(v[i] for i in p) for p in perms}
        if v == min(orbit):
            d0 = sum(abs(a - b) for a, b in zip(v, coords[start]))
            d1 = sum(abs(a - b) for a, b in zip(v, coords[end]))
            reps.append((mid, len(orbit), max(d0, d1)))
    census = {}
    marks = Counter()
    for length in range(6, LIMIT + 1, 2):
        steps = length // 2 - 1
        totals = Counter()
        for mid, orbit, distance in reps:
            if steps < distance or (steps - distance) % 2:
                continue
            full, through = count_at_midpoint(mid, steps, left, right)
            for j, n in full.items():
                totals[j] += orbit * n
            for (j, c), n in through.items():
                check(0 <= c < j)
                marks[length, j, c] += 3 * orbit * n
        for j, n in totals.items():
            density = Fraction(6 * n, length)
            census[length, j] = density
            check(j * density == sum(marks[length, j, c] for c in range(j)))
        say(
            "length",
            length,
            "density",
            sum(v for (k, j), v in census.items() if k == length),
        )
    return census, marks


def halfspace_paths(max_length):
    """Join two paths at equal height. All coordinates are relative to the join."""
    m = max_length // 2
    coords, adj = diamond_ball(m)
    heights = [a + b - c - d for a, b, c, d in coords]
    width = (2 * m).bit_length()
    heights_mask = (1 << width) - 1
    moves = [
        [
            (u, e, 1 << (width * min(heights[v], heights[u])))
            for u, e in row
            if heights[v] >= 0 and heights[u] >= 0
        ]
        for v, row in enumerate(adj)
    ]
    result = defaultdict(Counter)
    result[0][(coords[0], 0, -1)] = 1
    used = set()
    path = [0]

    def collect(v, steps, sig, signs):
        if steps:
            for w, e, bit in moves[v]:
                if e not in used:
                    path.append(w)
                    used.add(e)
                    i = e % 4
                    # 0,1 and 2,3 can be swapped independently. Record the
                    # first label used from each pair to canonicalize one side.
                    which = 1 << i
                    old = (3 << (i // 2 * 2)) & signs
                    yield from collect(
                        w, steps - 1, sig + bit, signs if old else signs | which
                    )
                    used.remove(e)
                    path.pop()
        else:
            x = coords[v]

            def rel(v):
                return tuple(t - u for t, u in zip(coords[v], x))

            sites = {rel(w) for w in path}
            bonds = {(rel(e // 4), e % 4) for e in used}
            sites.remove((0, 0, 0, 0))
            yield heights[v], (x, sig, len(path) - len(sites) - 1, signs, sites, bonds)

    for half in range(1, m + 1):
        paths = defaultdict(list)
        for h, item in collect(0, half, 0, 0):
            paths[h].append(item)
        for h, group in paths.items():
            sites = defaultdict(list)
            bonds = defaultdict(list)
            endpoints = defaultdict(list)
            shape = defaultdict(list)
            repeats = defaultdict(list)
            left = defaultdict(list)
            for index, (x, s, j, w, vs, es) in enumerate(group):
                for v in vs:
                    sites[v].append(index)
                for e in es:
                    bonds[e].append(index)
                endpoints[x].append(index)
                shape[s].append(index)
                repeats[j].append(index)
                if w & 10 == 0:
                    left[x, w].append((s, j, vs, es))

            def masks(rows):
                out = {}
                for k, seq in rows.items():
                    a = bytearray(1 + seq[-1] // 8)
                    for i in seq:
                        a[i // 8] |= 1 << (i % 8)
                    out[k] = int.from_bytes(a, "little")
                return out

            sm, em, ep = masks(sites), masks(bonds), masks(endpoints)
            byshape = masks(shape)
            initial = masks(repeats)
            base = [initial.get(t, 0) for t in range(max(initial) + 1)]
            level_masks = {}
            for sig in {p for seq in left.values() for p, j, v, e in seq}:
                levels = defaultdict(int)
                for s, mask in byshape.items():
                    both = s + sig
                    far = 2 * half
                    while both:
                        k = both & heights_mask
                        far -= k
                        if k == 2:
                            break
                        both >>= width
                    levels[far if both else -1] |= mask
                level_masks[sig] = levels
            for (x, labels), seq in left.items():
                counts = defaultdict(list)
                for sig, j, vs, es in seq:
                    bad = 0
                    for e in es:
                        bad |= em.get(e, 0)
                    bins = [v & ~bad for v in base]
                    for v in vs:
                        if v in sm:
                            add_hits(bins, sm[v])
                    for r, valid in enumerate(bins):
                        if not valid:
                            continue
                        for far, mask in level_masks[sig].items():
                            z = mask & valid
                            if not z:
                                continue
                            # Add a binary digit to many counters at once.
                            planes = counts[j + r, far]
                            t = 0
                            while z and t < len(planes):
                                planes[t], z = planes[t] ^ z, planes[t] & z
                                t += 1
                            if z:
                                planes.append(z)
                for y, mask in ep.items():
                    a, b, c, d = (v - w for v, w in zip(x, y))
                    orbit = [(a, b, c, d), (b, a, c, d)]
                    if labels & 4:
                        orbit += [(a, b, d, c), (b, a, d, c)]
                    for (j, far), planes in counts.items():
                        n = sum((z & mask).bit_count() << t for t, z in enumerate(planes))
                        if n:
                            for end in orbit:
                                result[2 * half][end, j, far] += n
    return result


def two_crossing_census(paths):
    """Minimum eligible half-integer cut with both path lengths bounded."""
    maximum = max(paths)
    densities = Counter()
    upper = {}
    for k, entries in paths.items():
        collapsed = Counter()
        for (u, j, far), count in entries.items():
            collapsed[u, j] += count
        upper[k] = collapsed

    for length in range(6, 2 * maximum + 3, 2):
        least = length - 2 - maximum
        # The lower path's 'far' is the largest possible path length
        # beyond a lower two-crossing cut of that same closed trail.
        for n in range(max(least, 0), min(maximum, length - 2) + 1, 2):
            k = length - 2 - n
            lower = defaultdict(Counter)
            for (endpoint, j, far), count in paths[n].items():
                if far == -1 or far < least:
                    lower[endpoint][j] += count
            for (u, j), count in upper[k].items():
                a, b, c, d = u
                ends = [(-a, -b, 1 - c, -1 - d)]
                if any(u):  # otherwise the first choice reuses the anchor bond
                    ends.append((-a, -b, -c, -d))
                for v in ends:
                    for m, number in lower.get(v, {}).items():
                        densities[length, j, m] += count * number
    return densities


def normalize(word):
    labels = {}
    return tuple(labels.setdefault(c, len(labels)) for c in word)


def diagrams(r):
    def fill(prefix, open_labels, new):
        if not open_labels and new == r:
            yield tuple(prefix)
        if new < r:
            yield from fill(prefix + [new], open_labels + [new], new + 1)
        for i, x in enumerate(open_labels):
            yield from fill(prefix + [x], open_labels[:i] + open_labels[i + 1 :], new)

    yield from fill([], [], 0)


@lru_cache(None)
def resolutions_word(w):
    if not w:
        return 1
    # Pair the stubs of the first letter. Two choices concatenate
    # the arcs, with or without reversal. The third closes them apart.
    i = w.index(w[0], 1)
    a, b = w[1:i], w[i + 1 :]
    n = resolutions_word(normalize(a + b)) + resolutions_word(normalize(a[::-1] + b))
    for x in a:
        if x in b:
            u, v = a.index(x), b.index(x)
            n += resolutions_word(normalize(a[u:] + a[:u] + b[v:] + b[:v]))
            break
    return n


def degrees(w):
    out = []
    for x in range(len(w) // 2):
        i = w.index(x)
        j = w.index(x, i + 1)
        s = w[i + 1 : j]
        out.append(2 * len(set(s)) - len(s))
    return tuple(sorted(out))


def restrictions(r):
    # Evaluate the exact local weight for every set of marked double sites.
    bounds = {}
    for w in diagrams(r):
        total = 0
        for s in range(1 << r):
            u = normalize(t for t in w if s >> t & 1)
            total += Fraction(6 ** s.bit_count(), resolutions_word(u))
        d = degrees(w)
        if d not in bounds or bounds[d] > total:
            bounds[d] = total
    return bounds


# A lower weight for a short tour is a sum, with one contribution
# per double site. Each row gives a common denominator and numerators
# indexed by the number of chords that cross that site's chord.
FIT = [
    (1, []),
    (1, [4]),
    (2, [16, 13]),
    (6, [128, 92, 83]),
    (220, [13513, 9097, 7453, 7447]),
    (110, [20152, 13021, 10003, 9019, 9826]),
    (10230, [0, 0, 2588440, 2307766, 2216254, 2358265]),
]


def check_weights():
    least, ceiling, choices = [Fraction(1)], [Fraction(1)], [1]
    for r, (scale, numerators) in enumerate(FIT[1:], 1):
        bounds = restrictions(r)
        counts = [resolutions_word(w) for w in diagrams(r)]
        check(min(counts) > 0 and len(counts) == prod(range(1, 2 * r, 2)))
        check(len(numerators) == r and min(numerators) >= 0 and scale > 0)
        fees = {d: Fraction(sum(numerators[q] for q in d), scale) for d in bounds}
        check(all(fees[d] <= bounds[d] for d in bounds))
        least.append(min(bounds.values()))
        ceiling.append(max(fees.values()))
        choices.append(max(counts))
    check(choices == [1, 2, 6, 16, 44, 132, 372])
    return least, ceiling, choices


def masses():
    least, ceiling, choices = check_weights()
    density, marks = trail_census(*diamond_ball(LIMIT // 2))
    check([density[length, 0] for length in range(6, 14, 2)] == [2, 3, 24, 94])
    check(density[12, 1] == 24 and density[28, 0] == 221672022)
    check(density[30, 0] == 1519813822 and density[30, 6] == 4464)
    mass = Counter()
    maxima = {}
    for (length, j), n in density.items():
        if j == 0:
            mass[length, j] = n / 3**length
        else:
            scale, row = FIT[j]
            mass[length, j] = Fraction(
                sum(x * marks[length, j, c] for c, x in enumerate(row)), scale * 3**length
            )
        maxima[length, j] = ceiling[j] / 3**length
    paths = halfspace_paths(24)
    check(sum(paths[24].values()) == 2353180586)
    cap = two_crossing_census(paths)
    say("half-space paths joined")
    compare = Counter()
    for (length, a, b), count in cap.items():
        if length <= LIMIT:
            compare[length, a + b] += count
        else:
            z = least[a] * least[b] / 3**length
            mass[length, a + b] += count * z
            maxima[length, a + b] = max(maxima.get((length, a + b), 0), z)
    check(all(n <= density.get(key, 0) for key, n in compare.items()))
    check(all(isinstance(x, Fraction) for x in mass.values()))
    return mass, maxima, choices


def resolutions(b, choices):
    r = min(b, len(choices) - 1)
    return 3 ** (b - r) * choices[r]


def conflict(source, target, mass, maxima, choices):
    # All charges are divided by the target mass per lattice site.
    length, j = source
    k, b = target
    pair = Fraction(k + 4 * b, 6)
    step = Fraction(k - 2 * b, 3)
    rank = (length - j) * step + pair
    if (
        k < length
        or b < j
        or (k > length and (k - length < 6 or b <= j))
        or (k == length and b != j)
    ):
        cover = 0
    elif k == length:
        cover = resolutions(b, choices) * maxima[target] / mass[target]
    else:
        cover = pair
    cyclic = length * step + cover
    # Nonempty even intersections use a chord of a spanning tree.
    closed = (j + 1) * (pair if j < 6 else Fraction(k, 2))
    if b == 0:
        # An even part of a simple cycle must be the entire cycle.
        if (
            k > length
            or (k == length and j > 0)
            or (k < length and (j == 0 or length - k < 6))
        ):
            closed = 0
        else:
            subsets = 1 if k == length else 2 ** (j + 1) - 2
            if j == 1 and k < length and 2 * k != length:
                subsets = 1
            closed = min(closed, subsets * maxima[target] / mass[target])
    return min(rank, cyclic, (length - 2 * j) * step + closed)


def log_ratio(x):
    # log(1+x)/x from below. The omitted terms are positive.
    check(isinstance(x, Fraction) and x > 0)
    y = x / (2 + x)
    power = y
    total = 0
    for k in range(1, 32, 2):
        total += power / k
        power *= y * y
    return 2 * total / x


def lower():
    mass, maxima, choices = masses()
    scale = 10**22
    total = 0
    for i, si in mass.items():
        check(si > 0)
        m = sum(
            sj
            * min(
                conflict(i, j, mass, maxima, choices), conflict(j, i, mass, maxima, choices)
            )
            for j, sj in mass.items()
        )
        total += (si * log_ratio(m) * scale) // 1
    p = Fraction(total, scale)
    check(p > 0)
    term = value = Fraction(3, 2)
    for k in range(1, 9):
        term = term * p / k
        value += term
    floor = (value * 10**12) // 1
    check(1505374418900 < floor < 2000000000000)
    return "1." + str(floor)[1:]


if __name__ == "__main__":
    hi = upper()
    say("upper comparison verified", hi)
    lo = lower()
    check(Fraction(lo) < Fraction(hi))
    say("lower calculation complete", lo)
    print(json.dumps({"interval": [lo, hi]}))
