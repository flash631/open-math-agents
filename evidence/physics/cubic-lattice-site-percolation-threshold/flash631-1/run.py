# SPDX-License-Identifier: Apache-2.0
"""Integer transfer certificate for nearest-neighbour site percolation in Z^3."""

import base64
import json
import os
import zlib
from fractions import Fraction as F
from itertools import product

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np


P = F(551, 2000)
Q = 1 - P
UNIT = 10**7
SCALE = 1 << 22
C, D, E = 1150000, 1350000, 1300000
CAP = (1180000, 530000)
STEP = np.array([1, -1, 64, -64, 4096, -4096], dtype=np.int32)
MOVES = (0, 2, 3, 4, 5)
PHI = np.array([
    0, 1482100, 2645683, 1379267, 1345683, 165683, 1379267, 165683,
    -1014317, -364317, 165683, 215683, 663583, 165683, 165683, 165683,
    -1014317, 367784, 165683, 745683, 29999, 215683, 215683, 165683,
    -964317, -364317, 165683, 165683, 29999, 165683, 165683, 29999,
    -2450001, 182100, 1345683, 1193583, 165683, 215683, 745683, 1329999,
    -1150001, -364317, 137122, 165683, 29999, 165683, 29999, 29999,
    -1150001, 815683, 165683, 881367, 29999, 165683, 29999, 29999,
    -1150001, -414317, 165683, 29999, 29999, 29999, 29999, 3222735,
    -1, 1432100, 1345683, 1379267, 1345683, 165683, 1193583, 165683,
    -1014317, -364317, 165683, 215683, 215683, 165683, 29999, 165683,
    -1200001, 367784, 115683, -418633, 29999, 108561, 29999, 29999,
    -1597900, -500001, 29999, 29999, 29999, 165683, 29999, 3222735,
    -2450001, 182100, 1345683, 1193583, 165683, 165683, 745683, 29999,
    -1200001, -414317, 29999, 29999, 29999, 165683, 29999, 3222735,
    -1200001, 317784, 165683, 745683, 29999, 29999, 29999, 3222735,
    -1150001, -364317, 29999, 3222735, 29999, 3222735, 3222735, 3222735,
], dtype=np.int32)


def require(ok):
    if not ok:
        raise ArithmeticError("certificate check failed")


def lower_log(x):
    """Floor of a lower bound on -UNIT log(1-x)."""
    require(0 <= x < 1)
    return int(UNIT * sum(x**k / k for k in range(1, 25)))


def exp_upper(k, factor=F(1)):
    """Upper integer bound on SCALE * factor * exp(k / UNIT)."""
    k = int(k)
    den = UNIT << 24
    grid = 1 << 80
    require(k < den and factor > 0)
    v = -((-grid * den) // (den-k))
    for _ in range(24):
        v = (v*v + grid-1) // grid
    result = -((-SCALE * v * factor.numerator) // (grid * factor.denominator))
    require(0 < result < 2*SCALE)
    return result


def contacts():
    """Exhaust all gap strings, including long returns to a forgotten site."""
    forced, corner = lower_log(P), lower_log(P/2)
    count = 0
    require(len(PHI) == 128 and PHI[0] == 0)
    for n in range(1, 7):
        for gaps in product(range(1, 9), repeat=n-1):
            g = (8,) + gaps + (8, 8)
            charge = credit = reserve = mask = 0
            for i in range(n):
                if i:
                    mask = (((2*mask + 1) << (g[i]-1)) & 127)
                    if g[i] > 6:
                        credit += C + (D if g[i+1] == 1 else E if g[i+1] == 2 else 0)
                if min(g[i], g[i+1]) > 3:
                    reserve += CAP[0]
                if g[i+1] == 1 and min(g[i], g[i+2]) > 2:
                    reserve += CAP[1]
                charge += int(PHI[mask])
            bound = 0 if n == 1 else corner if gaps == (1,) else forced - reserve
            require(charge <= bound + credit)
            count += 1
    require(count == 37449)


def four_steps():
    """A repeated contact at gap four with no intermediate contact."""
    unit = set(map(int, STEP))
    walks = hits = 0
    for a, b, c, d in product(unit, repeat=4):
        v = (0, a, a+b, a+b+c, a+b+c+d)
        if len(set(v)) < 5 or a+b+c in unit or b+c+d in unit:
            continue
        walks += 1
        for w in unit.difference(v):
            if w-v[4] in unit and w-v[2] not in unit:
                require(w == c and d == -a and len({abs(a), abs(b), abs(c)}) == 3)
                require(b not in v and b-v[2] in unit)
                hits += 1
    require((walks, hits) == (534, 48))


def endpoint_tables():
    """0 is ordinary, 1 is a corner, 2 is a gated ordinary site."""
    rates = (P, P/(2-P), P*(3-2*P)/(6-3*P))
    debit = np.zeros(9, np.int32)
    price = np.zeros((9, 9), np.int32)
    for label, (r, s) in enumerate(product(rates, repeat=2)):
        x = r*s
        half = lower_log(x) // 2
        debit[label] = half
        loss = F(0)
        for n in range(1, 9):
            a = Q**(n-1)
            loss += 1 - a / (1-r+r*a)
            value = 2*half - UNIT*x*loss / ((1-x)*n)
            require(0 <= value <= 2*half)
            price[label, n] = int(value)
        require(np.all(np.diff(price[label, 1:]) <= 0))
    return debit, price


DEBIT, PRICE = endpoint_tables()


def adjacent(x):
    a = abs(x)
    return (a == 1) | (a == 64) | (a == 4096)


def distance(z):
    # Signed base-64 digits. All coordinate differences have modulus below 32.
    x = ((z+32) & 63) - 32
    t = (z-x) >> 6
    y = ((t+32) & 63) - 32
    return abs(x) + abs(y) + abs((t-y) >> 6)


def groups(v, rows, w, two):
    """One row per possible group. v[0..12] is in forward time order."""
    left, right = 6-two, 6+two
    eligible = np.ones(len(w), bool)
    for j in range(2, 5 if two else 7, 2):
        eligible &= ~adjacent(w-v[left-j][rows]) & ~adjacent(w-v[right+j][rows])
    hits = []
    for sign, a in ((1, left), (-1, right)):
        for gap in (3, 5):
            if gap == 3 and sign < 0 and two:
                continue
            b = a + sign*gap
            good = distance(w-v[b][rows]) == 2
            if not two:
                good &= ~adjacent(w-v[a+2*sign][rows])
            if gap == 5:
                good &= ~adjacent(w-v[a+4*sign][rows])
            take = np.flatnonzero(good)
            z = v[b][rows[take], None] + STEP
            rr, dd = np.nonzero(adjacent(z-w[take, None]))
            z = z[rr, dd]
            idx = take[rr]
            path = rows[idx]
            ok = (z != v[b-1][path]) & (z != v[b+1][path])
            partner = adjacent(z-v[b-2*sign][path])
            if gap == 5:
                ok &= ~adjacent(z-v[b-4*sign][path])
            elif sign > 0:
                ok &= ~partner
            ok &= ~((partner | (gap == 3)) & adjacent(w[idx]-v[a-2*sign][path]))
            if gap == 3 or two:
                ok &= ~adjacent(z-v[b+2*sign][path])
            if gap == 3:
                ok &= ~(partner & adjacent(w[idx]-v[a-4*sign][path]))
                if two:
                    ok &= ~adjacent(z-v[b+4*sign][path])
            local = 2 if gap == 3 and sign < 0 else two
            mate = partner[ok].astype(np.int32)
            if gap == 3 and sign > 0:
                mate.fill(2)
            hits.append((idx[ok], 3*local + mate))
    degree = np.zeros(len(w), np.int32)
    debit = np.zeros_like(degree)
    gain = np.zeros_like(degree)
    for i, label in hits:
        np.add.at(degree, i, 1)
        np.add.at(debit, i, DEBIT[label])
    require(np.all(degree <= 8))
    for i, label in hits:
        np.add.at(gain, i, PRICE[label, degree[i]])
    return np.where(eligible, np.minimum(gain, CAP[two]), 0) - debit


def charge(x):
    """x starts with the new tip and goes backwards."""
    cost = np.zeros_like(x[0])
    for step in STEP:
        w = x[0] + step
        mask = np.zeros_like(cost)
        for j in range(2, len(x), 2):
            mask |= adjacent(w-x[j]).astype(np.int32) << (j//2-1)
        cost += np.where(w == x[1], 0, PHI[mask])
    v = x[:13][::-1]
    nb = v[6][:, None] + STEP
    r, d = np.nonzero((nb != v[5][:, None]) & (nb != v[7][:, None]))
    np.add.at(cost, r, groups(v, r, nb[r, d], 0))
    w = v[5] + v[7] - v[6]
    r = np.flatnonzero(w != v[6])
    np.add.at(cost, r, groups(v, r, w[r], 1))
    return cost


def histories():
    """All induced suffixes modulo signed permutations of the three axes."""
    x = np.zeros((1, 1), np.int32)
    word = np.empty((1, 0), np.int8)
    used = np.zeros(1, np.int8)
    key = np.ones(1, np.int64)
    result = []
    for n in range(13):
        blocks = []
        for d in range(6):
            y = x[:, -1]-STEP[d]
            good = d <= used
            if n:
                good &= y != x[:, -2]
            for j in range(n-2, -1, -2):
                good &= ~adjacent(y-x[:, j])
            if n >= 11:
                good &= n+1+distance(y) <= 16
            i = np.flatnonzero(good)
            if len(i):
                blocks.append((
                    np.column_stack((x[i], y[i])),
                    np.column_stack((word[i], np.full(len(i), d, np.int8))),
                    np.maximum(used[i], 2*(d//2+1)),
                    6*key[i]+d,
                ))
        x, word, used, key = (np.concatenate(z) for z in zip(*blocks))
        if n >= 10:
            result.append((x, word, key))
    require([len(x) for x, _, _ in result] == [230340, 104505, 153994])
    return result


def rotation(d):
    order = [d, d ^ 1] + [a for a in range(6) if a//2 != d//2]
    return np.array([order.index(a) for a in range(6)], np.int64)


ROT = [rotation(d) for d in range(6)]


def transfer():
    blocks = histories()
    key = np.concatenate([k for _, _, k in blocks])
    order = key.argsort()
    keys = key[order]
    require(np.all(np.diff(keys) > 0))
    size = len(key)
    dest = np.zeros((size, 6), np.int32)
    cost = np.zeros((size, 6), np.int32)
    legal = np.zeros((size, 6), bool)
    turn = np.concatenate([w[:, 1] == 2 for _, w, _ in blocks])
    triple = np.concatenate([w[:, 2] == 4 for _, w, _ in blocks])
    base = 0
    for x, word, k in blocks:
        n = word.shape[1]
        for d in MOVES:
            u = STEP[d]
            good = np.ones(len(k), bool)
            for j in range(2, n+1, 2):
                good &= ~adjacent(u-x[:, j])
            r = np.flatnonzero(good)
            legal[base+r, d] = True
            # Include the newest move, followed by up to twelve old moves.
            idx = np.full(len(r), 6, np.int64)
            for j in range(min(12, n)):
                expanded = 6*idx + ROT[d][word[r, j]]
                if j+2 <= 11:
                    idx = expanded
                else:
                    keep = j+2+distance(u-x[r, j+1]) <= 16
                    idx = np.where(keep, expanded, idx)
            a = np.searchsorted(keys, idx)
            require(np.all(keys[a] == idx))
            dest[base+r, d] = order[a]
            for start in range(0, len(r), 32768):
                take = r[start:start+32768]
                window = [np.full(len(take), u, np.int32)]
                window.extend(x[take, j] for j in range(n+1))
                cost[base+take, d] = charge(window)
        base += len(k)
    require(int(legal.sum()) == 1896797)
    distinct, codes = np.unique(cost[legal], return_inverse=True)
    weights = np.array([exp_upper(-int(x), P) for x in distinct], np.int64)
    w = np.zeros_like(cost, dtype=np.int64)
    w[legal] = weights[codes]
    return w, dest, turn, triple


def up(a, b):
    return (a*b + SCALE-1) >> 22


K = np.array([exp_upper(k*C) for k in range(6)], np.int64)
FAST = up(K, exp_upper(D)-SCALE)
LATE = up(K, exp_upper(E)-SCALE)
require(np.all((0 < FAST) & (FAST < SCALE)) and np.all((0 < LATE) & (LATE < SCALE)))


def advance(x, w, dest, turn, triple):
    """Calculate simultaneous upper bounds for V, four F, two G and J."""
    legal = w != 0
    count = legal.sum(axis=1, dtype=np.int64)
    one = np.maximum(0, count-1)
    two = np.maximum(0, count-2)
    out = np.zeros((len(w), 8), np.int64)
    older = {}
    single = {}
    gain = {}
    for d in MOVES:
        u = dest[:, d]
        wd = w[:, d]
        single[d] = up(wd, x[u, 0])
        for r in MOVES:
            if d//2 != r//2:
                gain[r, d] = up(wd, x[u, ROT[d][r]-1]) * legal[:, r]
        if d == 0:
            continue
        carried = x[u, 5] + x[u, 6]
        if d >= 4:
            carried += x[u, 7] * turn
            out[:, 5+d-4] = up(K[one], up(wd, x[u, 7])) * turn
        older[d] = up(wd, carried)
    for r in range(2, 6):
        a = 4 if r < 4 else 2
        j = 5 + r%2
        u = up(w[:, a], x[dest[:, a], j])
        v = up(w[:, a+1], x[dest[:, a+1], j])
        out[:, r-1] += np.maximum(up(K[one], np.maximum(u, v)), up(K[two], u+v))

    # For a blocked subset S, total starts with all base moves. Blocking r
    # removes its base move and adds all its outgoing mark effects. Subtract
    # both cross terms for every pair of blocked moves.
    delta = {r: sum(gain[r, d] for d in MOVES if d//2 != r//2) - single[r] for r in MOVES}
    values = [sum(single.values())]
    nums = [np.zeros(len(w), np.int8)]
    out[:, 0] = values[0]
    for j, r in enumerate(MOVES):
        for s in range(1 << j):
            y = values[s] + delta[r]
            for k, d in enumerate(MOVES[:j]):
                if (s >> k) & 1 and d//2 != r//2:
                    y -= gain[r, d] + gain[d, r]
            values.append(y)
            nums.append(nums[s]+legal[:, r])
            out[:, 0] = np.maximum(out[:, 0], up(K[nums[-1]], y))

    # Split the unused part of the base maximum across the remaining
    # perpendicular moves. Only one delayed payment is possible on each.
    extra = {d: np.zeros(len(w), np.int64) for d in MOVES[1:]}
    for s, y in enumerate(values):
        available = [d for j, d in enumerate(MOVES) if d and not (s >> j) & 1]
        if not available:
            continue
        n = nums[s]
        room = out[:, 0] - up(K[n], y)
        count_pay = count-n-(0 if s & 1 else legal[:, 0])
        share = room // np.maximum(count_pay, 1)
        for d in available:
            z = single[d] + older[d]
            for j, r in enumerate(MOVES):
                if (s >> j) & 1 and r//2 != d//2:
                    z += gain[r, d]
            fee = FAST[n]
            if d == 5:
                fee = np.where(triple, LATE[n], fee)
            extra[d] = np.maximum(extra[d], up(fee, z)-share)
    for d in MOVES[1:]:
        if d == 5:
            out[:, 7] = extra[d]*triple
            extra[d][triple] = 0
        out[:, d-1] += extra[d]
    return out


def certify():
    contacts()
    four_steps()
    w, dest, turn, triple = transfer()
    x = np.zeros((len(w), 8), np.int64)
    x[:, 0] = 1 << 26
    for _ in range(35):
        require(np.all((x >= 0) & (x < 1 << 30)))
        y = np.empty_like(x)
        for start in range(0, len(x), 16384):
            s = slice(start, start+16384)
            y[s] = advance(x, w[s], dest[s], turn[s], triple[s])
        require(np.all(y >= 0))
        if np.all(y < x):
            print("Contraction on pass", _+1, "minimum differences", (x-y).min(axis=0).tolist(), flush=True)
            return
        y[:, 0] += 100
        y[:, 1:] += 32
        x = y
    raise ArithmeticError("no decreasing potential")


# Exterior test on the five possible exits.
DEN = 100000
PAIRS = [(o, k) for o in range(32) for k in range(32) if not o & k]
require(len(PAIRS) == 243)


def exterior():
    """All responses of the fixed exterior, grouped by identical rows."""
    slot = np.full((32, 32), 243, np.uint8)
    for i, (o, k) in enumerate(PAIRS):
        slot[o, k] = i
    graphs = np.arange(1024, dtype=np.int32)[:, None]
    adj = np.zeros((1024, 32), np.int32)
    bit = 0
    for i in range(5):
        for j in range(i):
            link = (graphs[:, 0] >> bit) & 1
            adj[:, 1 << i] |= link << j
            adj[:, 1 << j] |= link << i
            bit += 1
    for a in range(1, 32):
        adj[:, a] = adj[:, a & -a] | adj[:, a & (a-1)]

    o = np.arange(32, dtype=np.int32)[None, :]
    a = o[:, :, None]
    patterns, sizes = [], []
    for t in range(1, 32):
        k = np.full((1024, 32), t, np.int32)
        for _ in range(5):
            k |= adj[graphs, k & o]
        index = slot[o, k & ~o]
        old = (a & (o & k)[:, None, :]) != 0
        row = np.where(old, np.uint8(243), index[:, None, :]).reshape(-1, 32)
        # A row is 32 bytes. Slot 243 marks an existing success.
        row = np.unique(np.ascontiguousarray(row).view('V32'))
        patterns.append(row.view(np.uint8).reshape(-1, 32))
        sizes.append(np.full(len(row), t.bit_count(), np.int32))
    result = np.concatenate(patterns)
    require(result.shape == (28652, 32))
    return result, np.concatenate(sizes)


# Four successive 4 by 4 layers. Products of mask probabilities are evaluated
# with integer floors. Only subset differences and sums use modular arithmetic.
D4 = 1 << 22
UNIT4 = 1 << 39


def plane_geometry():
    a = np.arange(65536, dtype=np.int32)
    bit = (a[:, None] >> np.arange(16)) & 1
    square = np.arange(16).reshape(4, 4)
    boundary = [0x1111, 0x8888, 15, 0xf000]
    row = np.array([bit[:, mask] @ [1, 2, 4, 8] for mask in
                    (square[:, 0], square[:, 3], square[0], square[3])])
    maps = np.array([bit @ (1 << np.rot90(s, j).ravel())
                     for s in (square, square[::-1]) for j in range(4)], np.int32)
    perm = [[boundary.index(int(m[v])) for v in boundary] for m in maps]
    reps, ix = np.unique(maps.min(axis=0), return_inverse=True)
    require(len(reps) == 8548)
    return row, maps, perm, reps, ix


def plane_plan():
    """All pairs (open layer, union of any of its components)."""
    buckets = [[] for _ in range(9)]
    for opened in range(65536):
        left = opened
        subsets = [0]
        while left:
            c = left & -left
            while True:
                adj = ((c & 0x7777) << 1 | (c & 0xeeee) >> 1 |
                       c << 4 | c >> 4)
                new = c | (left & adj)
                if new == c:
                    break
                c = new
            subsets += [u | c for u in subsets]
            left ^= c
        buckets[len(subsets).bit_length()-1].append((opened, subsets))
    ranges, points, sizes, targets = [], [], [], []
    at = 0
    for i, bucket in enumerate(buckets):
        opened = np.array([a for a, _ in bucket], np.int32)
        target = np.array([v for _, v in bucket], np.int32).T
        ranges.append((at, at+target.size, i))
        at += target.size
        points.append((target ^ opened).ravel())
        sizes.append(np.tile([int(v).bit_count() for v in opened], 1 << i))
        targets.append(target.ravel())
    require(at == 536453)
    dest = np.concatenate(targets)
    order = np.argsort(dest, kind='stable')
    cnt = np.bincount(dest)
    require(len(cnt) == 65536 and cnt.min() == 1)
    start = np.cumsum(cnt)-cnt
    return ranges, np.concatenate(points), np.concatenate(sizes), order, start


def plane_operator(plan, p):
    ranges, points, sizes, order, start = plan
    weight = [(1 << 60)*p**i*(DEN-p)**(16-i) // DEN**16 for i in range(17)]
    require(min(weight) >= 0 and max(weight) < 1 << 49)
    w = np.array(weight, np.uint64)[sizes]
    hi, lo = w >> 25, w & ((1 << 25)-1)

    def apply(f):
        require(f.dtype == np.int64 and f.shape == (65536,))
        require(0 <= f.min() and f.max() <= UNIT4)
        value = np.take(f.view(np.uint64), points, mode='clip')
        # Floor of the exact product divided by 2^39, in two pieces.
        v = (value*hi + ((value*lo) >> 25)) >> 14
        for a, b, n in ranges:
            for j in range(n):
                y = v[a:b].reshape(1 << j, 2, -1)
                y[:, 1] -= y[:, 0]
        by_miss = np.add.reduceat(np.take(v, order, mode='clip'), start)
        for j in range(16):
            half = by_miss.reshape(-1, 2, 1 << j)
            half[:, 1] += half[:, 0]
        require(by_miss.max() <= 1 << 60)
        return (by_miss[::-1] >> 21).astype(np.int64)
    return apply


def unpack_plane(data, geo):
    p, z, e, rows, encoded = data
    require(type(p) is int)
    # Byte planes are ordered from least to most significant.
    raw = zlib.decompress(base64.b64decode("".join(encoded.split()), validate=True))
    parts = np.frombuffer(raw, np.uint8).reshape(5, 8548).astype(np.int64)
    rates = (parts[0] + (parts[1] << 8) + (parts[2] << 16)).tolist()
    gates = parts[3] + (parts[4] << 8)
    require(len(e) == 2 and len(rows) == 2)
    require(all(isinstance(x, int) and 0 <= x <= D4 for x in [z]+e+sum(rows, [])))
    require(max(e) <= D4//8 and 0 < p < DEN)
    for g in rows:
        require(len(g) == 16 and g[0] == D4)
        for b in range(1, 16):
            reverse = int(format(b, '04b')[::-1], 2)
            require(g[b] == g[reverse] and g[b]*(D4+max(e)) <= D4**2)
    require(rates[0] == gates[0] == 0 and max(rates) <= D4 and gates.max() < 4096)
    ix = geo[-1]
    eta = [0, e[0], e[1], e[0]]
    den = D4**7
    delta = np.empty(65536, np.int64)
    for mask in range(65536):
        h, prev = 1, 0
        for j in range(4):
            b = (mask >> (4*j)) & 15
            h *= rows[min(j, 3-j)][b]
            if j:
                h *= D4+eta[j] if b and prev else D4
            prev = b
        require(0 <= z*(den-h) <= rates[ix[mask]]*den)
        delta[mask] = (rates[ix[mask]]*den-z*(den-h)) // den
    return p, z, eta, np.array(rows, np.int64), np.array(rates, np.int64), gates, delta


# The three disjoint pairs of bottom-row masks eligible for suppression.
CLASSES = ((1, 8), (2, 4), (3, 12))


def plane_basis(geo, apply, eta, rows, rates, gates):
    row, maps, perm, reps, ix = geo
    live = sum((row[j] != 0).astype(np.int32) << j for j in range(4))
    present = [(live & i) == i for i in range(16)]
    unit = np.full(65536, UNIT4, np.int64)
    opposite = (unit, np.zeros_like(unit), rates[ix]*(UNIT4//D4))
    opposite[1][0] = UNIT4
    width = 6 if gates.max() >= 256 else 5
    blocks = {}
    turns = {}

    def moment(d, code, k):
        key = (k, d, code)
        if key in blocks:
            return blocks[key]
        if code not in turns:
            turns[code] = min((tuple(code[m.index(j)] for j in range(4)), i)
                              for i, m in enumerate(perm))
        least, turn = turns[code]
        if code != least:
            return moment(d, least, k)[maps[turn]]
        if k < 3:
            f = moment(d, tuple(1 if s >= 3 else s for s in code), k+1).copy()
        else:
            f = opposite[d].copy()
        marked = 0
        for j, s in enumerate(code):
            a = row[j]
            if s == 1:
                f[a != 0] = 0
            if s == 2:
                f = (f*rows[min(k, 3-k), a]) >> 22
                marked |= 1 << j
            if s >= 3:
                require(k == 0)
                lo, hi = CLASSES[s-3]
                f[(a != lo) & (a != hi)] = 0
        out = apply(f)
        if k:
            subset = marked
            while subset:
                flag = present[subset]
                v = apply(f*flag)
                for _ in range(subset.bit_count()):
                    v = (v*eta[k]) >> 22
                out += v*flag
                subset = (subset-1) & marked
        require(out.max() <= UNIT4)
        blocks[key] = out
        return out

    raw = np.empty((3, width, width, width, width, 8547), np.int64)
    for d in range(3):
        blocks.clear()
        for code in product(range(width), repeat=4):
            raw[(d,) + code] = moment(d, code, 0)[reps[1:]]
    # Drop the recursion cache before constructing the exit products.
    blocks.clear()
    del moment
    return raw


def plane_bonus(geo, apply, rates, gates, delta, raw, z, q):
    """Lower sums for the increase in success at individual target exits."""
    row, maps, perm, reps, ix = geo
    b = row[2]
    groups = [np.flatnonzero(b == i) for i in range(16)]
    # Given R1, bound the joint distribution of the top two side rows.
    suffix = np.empty((65536, 256), np.int64)
    for c in range(16):
        last = apply((b == c).astype(np.int64)*UNIT4)
        for a in range(16):
            suffix[:, a+16*c] = apply(last*(b == a))
    require(suffix.sum(axis=1).max() <= UNIT4)
    tails = 256*np.arange(256)[:, None] + np.arange(16)[None, :]

    def side_mean(f):
        require(0 <= f.min() and f.max() <= D4)
        first = np.empty((65536, 16), np.int64)
        for j, ids in enumerate(groups):
            first[ids] = (suffix[ids] @ f[tails+16*j]) >> 22
        source = np.empty(65536, np.int64)
        for k, ids in enumerate(groups):
            source[ids] = apply(first[:, k])[ids]
        return apply(source)

    # Round the gains down. Obtain upper bounds on nonnegative costs by
    # evaluating their complements with the very same lower-sum operator.
    residual = delta.copy()
    classes = CLASSES[:raw.shape[1]-3]
    for key in classes:
        residual[list(key)] = 0
    mean = side_mean(residual)
    square = (np.minimum(D4, delta+1)**2+D4-1)//D4
    second = UNIT4-side_mean(D4-square)
    cutoff = 9*D4//16
    r = rates[ix]
    hi = np.maximum(0, r-cutoff)**2
    lo = np.maximum(0, r-delta-cutoff)**2
    tail = (hi+lo+2*D4-1)//(2*D4)
    cost = UNIT4-side_mean(D4-tail)
    del suffix
    opposite = (D4-(hi+D4-1)//D4)*(UNIT4//D4)
    for _ in range(4):
        opposite = apply(opposite)
    opp_cost = UNIT4-opposite[reps[1:]]

    gains, squares, costs = [], [], []
    for j in range(4):
        turn = next(i for i, m in enumerate(perm) if m[j] == 2)
        idx = maps[turn, reps[1:]]
        v, w = mean[idx], second[idx]
        for c, (mask, _) in enumerate(classes):
            symbol, shift = c+3, j+4*c
            key = (0,) + tuple(symbol if i == j else 0 for i in range(4))
            mass = raw[key]
            skip = (gates[1:] >> shift & 1) != 0
            v += ((mass*delta[mask]) >> 22)*(~skip)
            w -= ((mass*square[mask]) >> 22)*skip
        require(0 <= v.min() and v.max() <= UNIT4)
        require(0 <= w.min() and w.max() <= UNIT4)
        gains.append(v)
        squares.append(w)
        costs.append(cost[idx])

    lower = np.zeros((32, 8547), np.int64)
    shut = D4-int(rates.max())
    before = max(shut, D4-max(z, (D4*q+DEN-1)//DEN))
    for t in range(1, 32):
        sides = [j for j in range(4) if t >> (j+1) & 1]
        chosen = [gains[j] for j in sides]
        k, o = len(sides), t & 1
        # Use decreasing order of the computed gains for this entrance.
        for i, v in enumerate(np.sort(chosen, axis=0)[::-1]):
            for _ in range(i+o):
                v = (v*shut) >> 22
            for _ in range(k-1-i):
                v = (v*before) >> 22
            lower[t] += v
        # A separate lower bound from averaging all orders and using
        # x*y <= x^2/4 + y^2. Take the larger of the two bounds.
        if k and k+o >= 2:
            value = (7*sum(chosen)-4*(k+o-1)*sum(squares[j] for j in sides))//16
            value -= (k-1)*sum(costs[j] for j in sides) + k*o*opp_cost
            for _ in range(k+o-2):
                value = (7*value)//16
            lower[t] = np.maximum(lower[t], value)
    return lower


def combine_plane(raw, z, rows, gates):
    unit, empty, rate = raw
    v = np.stack([empty, unit-empty, unit-empty-rate])
    for j in range(4):
        a, f, h, *marked = np.moveaxis(v, 1+j, 0)
        no = f.copy()
        x = np.zeros_like(f)
        for c, mass in enumerate(marked):
            suppressed = mass*((gates[1:] >> (4*c+j)) & 1)
            no += suppressed
            x += ((D4-rows[0, CLASSES[c][0]])*suppressed) >> 22
        yes = a-no
        require(max(np.abs(a).max(), np.abs(h).max(), np.abs(x).max()) <= UNIT4*2)
        require(np.abs(a-h-x).max() < 3*UNIT4)
        missed = yes-(((a-h-x)*z) >> 22)
        v = np.stack([no, yes, missed], axis=1+j)
    # Section 14: 108 units on the input, one opposite and four side maps.
    norm = raw.shape[1]-1
    error = 3*108*norm**4+5*sum(norm**j for j in range(4))
    y = v.reshape(243, -1)+error
    require(y.min() >= 0 and y.max() < 2*UNIT4)
    return y


def plane_test(q, rates, y, events, bonus):
    """All 8547 * 28652 comparisons. Q40 weights act on Q39 masses."""
    def mul(x, a, ceil):
        bump = (1 << 20)-1 if ceil else 0
        high = (x >> 20)*a
        low = ((x & ((1 << 20)-1))*a+bump) >> 20
        return (high+low+bump) >> 20

    def slot(m, s):
        return sum(((m >> i & 1)+(s >> i & 1))*3**(4-i) for i in range(5))

    rq = rates[1:]*(UNIT4//D4)
    r = DEN-q
    val = np.zeros((244, len(rq)), np.int64)
    rhs = np.zeros((6, len(rq)), np.int64)
    for k in range(1, 6):
        rhs[k] = mul(rq, ((1 << 40)*r**k)//DEN**k, False)
    for h, (o, k) in enumerate(PAIRS):
        b = o.bit_count()
        base = (1 << 40)*q**b*r**(5-b)//DEN**5
        x = -mul(UNIT4-rq, base, False)
        for m in range(32):
            if m & o:
                continue
            t = m.bit_count()
            w = -((-(1 << 40)*q**b*r**(5-b-t)) // DEN**(5-t))
            x += mul(y[slot(m, m & k)], w, True)
        val[h] = x
    require(val.min() >= -UNIT4 and val.max() < 2*UNIT4)
    # First group the rows on disjoint sets of columns. A repeated subrow
    # needs to be summed only once for each entrance.
    index, size = events
    targets = np.array([k for o, k in PAIRS])[index[:, 0]]
    require(np.array_equal(np.array([v.bit_count() for v in range(32)])[targets], size))
    pieces = []
    for j in range(0, 32, 4):
        sub, loc = np.unique(index[:, j:j+4], axis=0, return_inverse=True)
        require(np.array_equal(sub[loc], index[:, j:j+4]))
        pieces.append((sub, loc))
    least = UNIT4
    for i in range(0, len(rq), 192):
        s = slice(i, i+192)
        tab = np.ascontiguousarray(val[:, s])
        totals = rhs[size, s]+bonus[targets, s]
        for sub, loc in pieces:
            part = sum(tab[col] for col in sub.T)
            totals -= part[loc]
        least = min(least, int(totals.min()))
    require(least >= 0)
    return least


def four_layers(q, events):
    geo = plane_geometry()
    plan = plane_plan()
    for data in PLANE_LAWS:
        p, z, eta, rows, rates, gates, delta = unpack_plane(data, geo)
        require(0 < p < q and int(rates[-1])*DEN >= q*D4)
        op = plane_operator(plan, p)
        raw = plane_basis(geo, op, eta, rows, rates, gates)
        y = combine_plane(raw, z, rows, gates)
        bonus = plane_bonus(geo, op, rates, gates, delta, raw, z, q)
        del raw
        margin = plane_test(q, rates, y, events, bonus)
        print("Comparison", q, "to", p, "minimum slack in units of 2^-39", margin, flush=True)
        q = p
    return q


PLANE_LAWS = [
    [45200, 3145728, [523869, 254223], [[4194304, 3144140, 2924798, 2505509, 2924798, 2257840, 2318970, 1996672, 3144140, 2336577, 2257840, 1854344, 2505509, 1854344, 1996672, 1597742], [4194304, 3001684, 2472637, 2081388, 2472637, 1642610, 1744305, 1221532, 3001684, 1716453, 1642610, 1107136, 2081388, 1107136, 1221532, 651557]],
        """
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
CBAgQIAAAQIECBAgQIAAgb/G/wFnmWVk
        """
    ],
    [42100, 2852127, [523869, 254223], [[4194304, 3144140, 2924798, 2505509, 2924798, 2257840, 2318970, 1996672, 3144140, 2336577, 2257840, 1854344, 2505509, 1854344, 1996672, 1597742], [4194304, 3001684, 2472637, 2081388, 2472637, 1642610, 1744305, 1221532, 3001684, 1716453, 1642610, 1107136, 2081388, 1107136, 1221532, 651557]],
        """
eNrteQk4VV0XsKJCIZEhmadzubiDEpUk0qDSHJExKpVKGVIRMiQqJYQIkQYZopIpQqEoZKgMSYOkkE2p/PsM97rU+7/v+/3f
9D/fXTrO3nvttfaa9zri2OZod9ozlqfqkGxP1iVh122nDSyaM2287Qx0xCXOFWY9H7j1YPa7u7P1zt13WRGqe6xK6FTqFEvB
9ok5kZqcRWXPzi85u3fS88rNW3zoDwJqTCZK5WQoztlooyDIOxiwjW60Zdq1/tgJXpJrOdUPUO96Bb/n8S9cmGvRd8z/ULXw
hfM3nO+9VKwYr33Asa/3+OW0t7O5n1v2pOuVWB3ebaY79crhTlP+3M5Et6O7b9n1eCx/pTfX58q0w+dJAkus7pvqmKrEnxeY
2bLMwJ1n06UfE3sm+KQtNfyx4Miu5/2vhsXV7/Wk1VkYaDmvn5F92YB3B7dM9JHeiFnPZ5lnTVgnKsj1fjxvS/4riZrTlr1F
19bMu5a5d+ZsM3uO/ZkTEdKFdTyLXah1Vzdf57k5v42qN/3IrDiy7xLBxWucEzhetvFGC4d/ffDds0ehW7LM0eLMhZdBGVSe
ff2POYaEVsvycSpNv7rXVtIiIeVbzUcJTzOFjXyzF7UeM3jRa72ZT/zju8zKVesmVA2rUtqp8/buE7jsYfLzVMH+WOR2QomY
kHh60sC3F2rfpyof/+aanRKavK1xVd/coi075/pbPUlOEi27c+BHRGFopkt08gb5VvdFDXuurct6Pm12V3tq87mDe053zcn7
cbNzMzL/e6z7E3AwL83o+6L+KrdXR/Wqd7p9lby6pCZw57TvfsK0bp16KVVH1QMFd3/cTbJPyelZ3Dbsv/tp1BGn3FuJRoGL
r4uIP//c/yJhXgu1s+HMqYjKSmXPe8MhAptyoj5Qb0Z/nurcfiYszOSxY9XFd59WDhuXLhQxlJ44f2n7jA9k53KXBa9P67R2
zz05267CnHt/os885aCA68sUuzznm4UctPNPX3xjb+YLfxUht2QL2oVD9ycrF5692pk7fqPDgRViTYWTY2a9XX/vSk7TjKmS
c6/Vzl810eR0iqd3c6XwCi0VmWRhkUYDngnvLI+7Vb8XDevZVBonbCdy41hnVq36OevyRe1z5G6ZL3IK5FNVvG0VrR/WJH7l
x5maODtR1TzRt1I7nBOHjpOvHhYcOnp35z2RFhmy1Y+cj/ceD243fWQzSUak7WzMjIaA9d/uRJWMlykiyUxfsj3xpH3L+UZz
oHZzWZlXSeO2zEBT++qY+vS3s3K2a97cZae1ao5Hr5g2XZtUXRwR9Pr4weM66o8MeiOT+1SlnO1z98+L1ij3zbziy7XsjYOE
aRDXsTgnKWU1nozw0h1Se9Zsp3DZyU4JK9mTtGDPo8vBxdXTTI8L1BwaTpM5Ylckdy+kpnfip69eAac6Fuo0HlZcQV7i6H7R
eqtYub5OfNOW5LWFOvOOrmxzXdXkbWW717RQ2TTozLMcoWnPzmVWNfUCh+s60id9U/Izbc6eDGx7b/KyxSxwm7Cf5mvfE9lN
Mm5+jQ/eN1glh1PkudTyddoeObeRXOoGOedf8in/5hMpo2u+LU1atyjAP570IfbFkO+D43WtOxZkhLntISVQKmo9ght7n7hs
aTnb8sSmXcDR6Jvp8Sj7B7ntvQ/qG/il5/KWN5K5pZUmfS6Z4vRNTK/8Jf0Sr83tirlbx0UJTb0U7Bt2UDzE3Jr65ojd4JPv
3oZzT31aJGeTY21uLeouUJ8hePpyBT+peUF+eRFNNdDxAdi2XCtBR8fGQbxG17TJQEbkium+ibNXhEWRcj58XDY8RQ/MK7QH
fOZD8VdXNYW33wQBBXMzndqk3OzGz/MMBwCs45BQc/UraBHalWhiuw+kUmoHOK3DVSpqr4D9EO30gPbNwCvWOlmPA/iBmWDy
UMLFF7Ka9XoAh8zjrqR2/Y9Jsw3uNu6c0FHz5dFl46fDB7hqPQQyX7+ctKM/X7nErzYaiZ2y1kPE0Xf6qoYvt5ZMfO++Nvpe
esRW0wrHyGsm9F2CA26ZNyK7lWcL+HLeeH1IfH30zVl+R/kjNL1yDvTPX/e2I9w6nSJ2ds7ULZbL+ozkpti/XCH2/dKDNxEq
NRrb6BGd+0i6oXHj36i9WP0tKcHFOkb/mPumGJUGrscxMlN9r5wY+rnD3jGLqyvjs3aJf8fcvVlGhVmrD+UD/Xknt37Zv4uH
1mlelb2yYGLf60q3uR/OHl0GzkDVRE47zA83TA8f3AVegDXANsww5aimzw2IaYdPcL6InfdCz4JVBRJnzGMbrwffm/uRe7xs
2eFVT25sBc0HqxT2TDe50Jan/hNcBZ2TrWon/6wFCgeWgQBI3BP06uvw9oxZd9aCfVY1QC1mSvhOuLwUPmrwyW24nAG6wGOw
FvwA2mCbNCcQgMsVhM395r2Yd625oAwYujTXf8wajJJSAOvhurv3/WN7gsZvu7YITAdbQHwXKfW70xQpguqzx+ew3WYAdVwn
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
ChsL3A9MtOWZsk0kItCjWj7de8+Sb0/HC8c05UeK9dcJxRyJXz5txtbDYN5E99TMrfa8thIbq7POdXPPkpz1JjQkzSy8SrM9
8XokrfaRbUJkcP+dudZfjl7QjrEKrPHMo29c2Jgq13Wjk+f80LrrBd99RedPl+3jX0KvTNwvVbXdcPeSCYnvQEpfQ4lRYiw9
5EOwWYOe6CqT7/bzX57Mta22vWzRollxR+x68XGOXNl+ueGUZJMZJXwliNf1FteJEdeyknSDfwjf7flZYSd3VoS0PNmMPjMh
6iFti8Tu65ays4/dWPA2c+ixZriffq6yBqm4xNl4Lb97kV32kJrh45nPbbdsaDrxvtHFP2DJq5tU1x376NzCcfe2xQStfdu8
eFfD6e5FgreunpYcrBV2cFworWjDHzL9U5zw7X2T0qirA5eUJG+fPJuzNOwd8M9KdZkSoSFR+rD79ImKQ1d8xl3xTAxX+FCS
6r060VCor4D3/gLZlADJoy8mRGYMiMrwOhuACHGRlXUf2rnr1zjMeb/xWJ3D3K99e7Z769q8vPgg/WyK8yE/MRv/J1ujfH3k
OXcqfifHBi6hHlIXGfA0JOtVGfD1e10MCOmbr6V0ULqn5Gp7VaTP+1LL2XIr++JX3w86lVOH7CvyF14r994+Y3Nkykst5PJk
bz7ZptoDonZHxKIRBEng6eJX/zCenv2+JC4lCKkLmBgm0cuROXi1DXGG6PNJBe7nOjPCtbMmItLIeQRQnPpv+Vrw8CI4tPyo
u9J2i6u7MLI6cnzhbqX8hNKKFaI+26SFeM/KDX+223Og4LtRc+90WgNPJ09Bq0/1LT4DqabZblJHfmh3rF6Zn/Z25xED8okD
rsry35q2TDgxU5WuXHC08/XNuLyjNNWdM/hKpPl6itpatn+t9U07ZXl/pfOGnWd2CkjujnctDV9T7fyScpVikQeke1csWPZt
d1Rojc/Sxz1rxi9/cM59waM38dN7Ou0uOCxsSKDl5kqR41/3+G/WXlq11z5l09O2NIQn6yrJYiHVS9fm8A9DDg6hao9Fsza9
W7Q/AWmEqm0679StP70s9dBR5B4ii3Rv+CJWXmpzBmLewOfURv7TXZMFu/XiP89tiqsjGQ44Csx7qpep+G731ylIvcyCAau9
HfJKeoIXESUkJE+vqvDNa4T2ejxSC4kltb/zLRAQWynPhcRNP4NMCRyuug2XV8PnOHzirK7dQ6YiJogIfMqR7druSAxc3kbY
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
        """
    ],
    [40800, 2684355, [523869, 254223], [[4194304, 3207656, 2924798, 2505509, 2924798, 2257840, 2325937, 1996672, 3207656, 2336577, 2257840, 1854344, 2505509, 1854344, 1996672, 1597742], [4194304, 3001684, 2490006, 2081388, 2490006, 1642610, 1744305, 1221532, 3001684, 1716453, 1642610, 1107136, 2081388, 1107136, 1221532, 651557]],
        """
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
nUhwmTNTl3LWpEU4OiGTXirvF9sonmlJjHrS6a1HLyzfmosPlIrWRzg87hnyW6v0mrqkM5P9qvUbo8Q+JfJ+q9cV/xNuy+VD
7/V5b5eIEZUlE60X7Xy7H93HePw53jH/BPx1oPQxw1qt03KKa6tI5Ft3MX+bfSsRc26OoVeFNsE0BMJzz47y9581CR0fM3+A
R7k9vZl+tOzoGfycT7oX91G3A8NT85pGqBKU6E3xbPaHRoEsgrsdLJ0CioJNY34n7cV+aoqFcot4bgiqFTx1yaopmTOmuCnL
Le8jWif0rrKV0UaQVGDwxbUK2RmzhLjrbD8bFz2uVn07mXYWh6PdL6l+0YKGUfGC2WgBKS9zcYPB6OpnSi+rF+OIryxgk9lC
lrVoV3zUQGcySnohLkNBZCXRsxBkXZwsad7MvRpkW6pIS4GaL62OnD+ahXNBeLraH2wdfigmzSe0Q6G3fm51CrzYN7l05gT/
lJIGOACagSX3g0v0dHKuz5eXMQiSX5dmU9G8OS/3od5DaOs+QcDPzJ6rFUkucQYunMftzxdGqYcU+atuT4R7UrOdRXjq7J+a
63l4pMqY00bpFnL2V4yxO+NTxwF8vI/Cl/DuznfdFVUTR5mLJ8WJvXFgSFQUlj+iERusvJq9FUX2yj6FZPubyJmHC8Xank8q
Q6JRS3f3KLJ0jRSZa569/MlHtFa1rhrgrbz7/Pib4QgnClXbWJE1WTXUmxfHg1Ib45+khNSrJ5sWvOinAu81iTDdOD6c/vbm
XQmSz8KDdk1MdHhe1n0EQl/nOAryuSiL+F17L255dEg9inSpHtW70lEqNiwZ/65rnpOJRoVkInbbUOGDiNVZqlWysLhaZmbA
+/qH89TH5a4qunOZsDVGutzplY+28aikrmSf52N0kzenlEqb26ijNLyD60tP5oablyYvb0qenLRUbyREYp6+2MLz+UOaHeVe
pOum7tdun4Kxm7q1MhMfvi3jDjjGKqza+zfINhrtxvdsSbcy36xcHZUO6ijrBL9+63mC7+A8rBTm0CT6zqSGZvYG54cbDe8F
1Z0udOSLBh0Nr7hJor4cyxZzeuWKRDQNYMYfWChcGhbQauRM9sFxP8hNas068UzW1uvvPyrDacJVXzM6RzsFvUSatM+pdmp7
5q/Vkg8sy88cZ7NEPsj68aKPGLdko4jgfq3X9NFbFW9s6ie7Uk0kzrPeIo36WcLy4224nMSHjZytrfwPs3KiQYG1aYTr8c56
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
        """
    ],
    [40400, 2629829, [523869, 254223], [[4194304, 3201247, 2933586, 2505509, 2933586, 2257840, 2330594, 1996672, 3201247, 2336577, 2257840, 1854344, 2505509, 1854344, 1996672, 1597742], [4194304, 3001684, 2490006, 2081388, 2490006, 1642610, 1744305, 1221532, 3001684, 1716453, 1642610, 1107136, 2081388, 1107136, 1221532, 651557]],
        """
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
2UCG0JK0Ox7S5arC21NzKllyW8uS78mJv95hLu8SxcTIePl9Bc/EFuC/dL1Jc1XAm5Szh7q4PtMrrYLYHt6+uozmw3VlP+tB
DXlIi3iG1i9bTxli3EkMeBxqkknLBBVDEMRfX21yQL1XBbLPvU6rwARFTnJCA3A/rUvUIQgl4nm758/rzVmSb/LoNpS/Y+1s
KL4DDl9QYVAndJk5uH610fHI6HWX4ectnyjKpvaSScQrlXUkvj7tGWjHRLf6/D7d1oxcCQWNNrMCnSUnuHxHRA/ZnC++VyO7
fNWyTYePhHsJ5FiYtyS/t1qd3+/N9vXDZZ+aZ684Fz28O3zd3eklfvSDYWfcKH1iRPnUZ1YuqyR1ZZnPzFVK9fmeYrvoVjKd
3ZAobfnygxCBGA1t/hLxwEndeefAssmGOPWP3OuGm0Zdv2UPdR71ZAS6p/nGNLqWJVbuwO339p+mvSFp3M/IsyrU3HlYIO/K
HZ5zzDp5Aj31bZaxl6InV4iCB68nOwl0JVRxJ54p3nWXYLlU2LX3Xv2pANnb5xzteSAru6c3VVq3qe5UaYn266GuCjMdvhV/
9MzijDcF/qcXTQrlll90My4Wk4kbaxRpXrdJ6k6F6a3AlOnaxLPjKzuy+gtM9lMPdkZfmazYqRurJCu8vt55+j29aQnTZCV7
xx3Drw7JhPwygkWQtMv04Aij6i4xAyOCI++aq3pHbB7E21Psy1Ze2R4tv9H7rQaFjz/fmT0qzqx6Kmoh+zfgxIV2yN45NFxy
49SmuD1ffM9vKCtJb4if7Nd5lR01eF/2YOSAMU+wwOVjQW3KTJuljW8d3ix98/7p3ecNBG5Q31jN1GxEfNAIturiqMZLgtd8
UqM0ns5UX8wqvXfVJildG0Zc1Fo9WWpC9OUwdrOX/LQmedFCxh8OmFBtk1q0t1t0Mace8evNemeFK7J3E6331hlekgxsOGAi
cfOW59tTVUA62N+Yh2JbU7KM1e2Hdjc+3OBSblw1KGG2doJmzyE5PtVVkMgFVXGwYvOxhEefqGZ0qKrjFF3YRUQI4Q76RSkd
+58WUXBcvfPY0fWwu/qrg3S2t/H01xIjjO9BW++ve6/4dGLnkQrnPvr4V+P3Qgsqbg7FPm6MrygLtV3vOEAsDJGsjvgi+4T5
5Ml6JabR3cNcS7vWLW0+/7D9pbCo0xbD12IsXSG3GfPKnkdfmhjjTE2PZs3Zb5Qy4hEnmrbvdquRy53QW/1Pwt37R9+EVUTa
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
        """
    ],
    [40200, 2608857, [523869, 254223], [[4194304, 3252879, 2939459, 2518068, 2939459, 2257840, 2344619, 1996672, 3252879, 2336577, 2257840, 1854344, 2518068, 1854344, 1996672, 1597742], [4194304, 3001684, 2517547, 2091821, 2517547, 1642610, 1753048, 1221532, 3001684, 1716453, 1642610, 1107136, 2091821, 1107136, 1221532, 651557]],
        """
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
k490ATilsmnIproqM06TUIvMk6w1KfySMsfOHpOxS6Jiun0M1KxZER78NhnwC3vZtDBiY7xj8Wj2lDNk+c5VvCxZEWSrbxbb
/rlsZ3l3anmWr2P6ZTQOpdqklWyskTQE7zHdxwxhmSZ4ZDAYlMiisrKPuW2agg+kzLQCFH9d1DeXqKmLSWBSAw1GQhWTO3N5
SsK5Sbigltr3YpCepsyIe+tha7XMsHTDeCexLb9c2DyT0o1pZKW30mQCn4vThKx/LeBUSL1aqAZBxnSDwuu0JsU0i8KK8oD1
jsmeFciE+0xpiapVzOyxuJgYw1UJpzLMlB8n9fMlXj0koVz4VjIVp00VaYaIOQuiy873Ow2qKj3TW3V+U6b/V9jJC5ZW3vOg
pK2Vw3qPlIjQdBbKnT5/SzfRLlrTpjfWmKCMcZhv6E/xms9N+fVsUFocjQ150IULNPs5YTzBhpGVGUijxCIi9dsUXWXpUcGO
9lacXMJ/ooQwVD+NaQBmXhxrtKsYNo4QIwQST6crNG/iMd9Qlo/lHg8u/6n2B8zvM7d3/SvNv8/ZczE632r+9tDtNe/v78vG
Dc/ZtGFn8n3TCf4df7Aty6LP7/q88RQb37BjScc3Hp954RLa5hfZydZfF1moz7MeNJt8Nh7213XymXHcJJVnL0+0ft7YcvIz
07m1Z5bW+6+L9Iv0ODrrqIwXozOPzl8XWrZ4/nP1uqetRVl43WJnyon8C9vmdfX8Fceus6yyT7qOf3SZLp7FmstC9vJqXFQ6
fCc/6IKFvpEPZvSrf19IAnxEDOB8fNhm+yVmudJGchT9QznFK7MosF3RspsMigvQ0N5EQ8tfadCrnjjhyp6gRTxru0YN+Mt3
lIpmkCwEQYG79wRSOoLExgM9TXn/7nm6HobOwB565v0Z2Ta+kFhePSaii2LiItrwSrtLN4uGki+zWIItcyXvLPKzqdY839N5
87dNnEZrcOPlG42htehDvrhKbOLm3k7eVJSv81ev3ucD34OgvIc06n8XBC5sQy+Owb/fFpWRNcCj5s08AAEh8mtTBpHg8t+/
f2fzUhyJtWkPMtssoqC1WdvFPMguIOW/0S4GRRSPbcQ4ZciLn8UC88we8wwbisxl/maGn4UIvnmVflbji6iIEkYxY5v2oLm8
w2I0wTAnCWn9RtyziRtYTtnFq/KLmULtI8BFT2+L4Ndr4Kn5CJ14qEnN/8hYvMqrp2ceMh5guTcLJfE4f2He8zK8GE9zcMha
7xVfElzU7SUY+R89b6rKzDHGdmTnBXmvHGJkhVm9qjpvEntMpn+xW2YTkK2xUMxdGZJ/Kaa3YAgiVekgKQRCHECbbOyZbUR2
IjJZuS1GcmxcOtHPfwkdmv7edpq96XJVyGybzxqAP9oHNAi/PtSqkP2pD3r4d1sl+Q7FI9yZf1etewaBX5ITKuthtys8rPYv
WGwXpwIybPQtNR73lMazHoAcSZDuCAXIIGgLD6kBD2h8x6DwwYaCj/HCvzB8/t+rfgsDQAIygDp682CLK7I5GgN+zyk/H++P
L4Ef8f6HOAp+L5JSowaKgGoGgzonADxM4DdIpXD/AyrALTfCjtJ+YAn4eGfAP3B6wuhg7AtJ0Oh3mQYQWTrzQYwKgGQ/qFof
9pkTfioRQx4V8HPkD9nXe2eCvydB3cnwr6VEbGv+BX7jifXz1nTCenPkh7qUFdj6o7LmZ8Reg7nKYwQGJQ/BXbZeqypGJdZH
RKr3ZzwJN2tHmbXWCuH11gHwDxy+VjyhgbNG42UT1p/UOFaZUOb8tYxWSDTRwfWGWusqVLhWkbOHLJTeXX1SKgNkbHgzy8Ou
/EhgkcgtPLwWTAo74+cHrnG7amytJcHC7epjdw9ca2k5TYhr3G61fGKLVihMFzdZfSXHr3nXuq65s+2+Uqaoe6GZVHvxCZKQ
V5lrmQvCdSbekSCPxVvZKMXtvsqEysUCSoELFQMlwY1rOlQqEYASeMVlLakCApbB1y9slbcRUKt74F5WhRvzQc+GXHLIJYc9
GKCiO9yS8cZlEe6Lf/dNDDxG6GsdmlZWQVErwa6Y3NfKlatMxWWFHSHiKB+uUBk8Vnv5PcFAEUsxfPbFPQBUKj+oYWX3gqLm
tBuA+JWyKL8eihYAkIsJiUa+Cq/IJqHohpTNIOWdLCrDjP1dBOyCkjNd8VKslAWSzFO81YEKFDL4r6k51/sXsYKMoqjgUwLK
US5JEB64WecoTlGfVh/rA5VieleKd6ZHYQMVxv0db4ehiKQfClu/hmdpB37ltRfkRoAq/Mu7YQJ2SMs+gDxqdlfSNGhiqFj2
LaeXiUGJML3NRnbMQzkmG/Bwg/Vu3WKzN1JQKQ4qd14TpVotgH8g0hKm+QXeu0fBH9z+ONrRjna0ox3taEc72tGOdrSjHe1o
Rzva0Y52tKMd7WhHO9rRjna0ox3taEc72g/b3zZG/BI=
        """
    ],
    [40100, 2600468, [523869, 254223], [[4194304, 3259391, 2948291, 2518068, 2948291, 2269157, 2361089, 1996672, 3259391, 2355345, 2269157, 1854344, 2518068, 1854344, 1996672, 1597742], [4194304, 3007693, 2525111, 2102306, 2525111, 1642610, 1760074, 1221532, 3007693, 1716453, 1642610, 1107136, 2102306, 1107136, 1221532, 651557]],
        """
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
eNQGP6bzZnvbdHZPG7+Hi+kK8J6yT8l1V2W01HfN+hxUTLYsVFggMncrbV0V+XrmW7HEcPgayh/HGBKFykgAoPrV+z6581H/
FvyZrl+Xo8Mg7KuLwPYhf5Au6IB2Jq/+ddipu3kQdAT2GxHU71k5BgIFgTJsOm0UcguMfUG6GqBe7VaQN0iHA6Su96/Cove2
PPhz0Nr3JqkfXkFfQMvso1n5V20XJ6DGsZ55hy6PWtBfdx/1HGUmryKQLyiczFdeGKROB/ryL7rtry34L07oD5SBhkFG//b8
y/4uKiCRf7qhMUjmv3WQIuh/CdGt3VovWOdcz/mIX75adyDIr3NgHBSo9zdHp1cxKMAJRP93Ev8KvxEI/3+i6Pmf5bvbqtpn
bnN6L4ORslgEv29VOQ+WZ3L0/bUm1wyAMP/hQbpvAejv4+z+JQH/qWnYT/cvlHra/WPW/5Ut2YRUrr0KVF/bb/KXnes937r8
HXs7CQ6Q9l8eHPgfJ2kQP0jsLzr+dw3ggnf/AOd/3wbUIaTTjRrRaHA2N25AQdsXlgiqtNvbukphYXMuGAd6GdGrmNdJd6uN
ZbDbDn7SvB2qaxkh4IJjVvP4q/a8dY1s4MtG8J++iuz8NHpCxTOgAUsJ8saVJ6NsxKgxddqfSM9MzRZzCcOWobNlqvlZE1i0
GBYVOai/HBq487acNlBVJNLkH4yQDhJPYmgNcot5twrQj8mcdORjtn3LPSoPzSwN521PjCXSxCMBSSYnU87aQzY3txz3xyH+
votvj04l3atfCNhf76ahkdhb6zvyuPkWUzeepXM/1a+eY2gAokYcOvnlkFfF/n/as7KQ287yfIq5qCB8khhPzvmHPe81Dzcl
6U3/9qrQG2+8EAR/gzGKoDlg2h00cbfZlIo3TZqkSkoVRRzwwunCW2lBqVAckFIHcmVAe7XoabKhCMt3/Ia11t7/CRmoZX05
+99rfcM7v8/7fjv/ff+b/vcX13bfvLX7z288+I0/25n/efFLP39h9+Kbdp++tdv9+muPfX73sd23Hv/L3Z+DRZ76g5/edfbI
v22nf7P47rMffOHjH//bu59dzy/++MN3vfNs9/jTX//QZ5/88svP/8kzUf7SD3/zo91P/uPhd39g961//tynnnvfV3/8oXc+
8PDux//w0Cd3D+8+8oHdA0Dve//6/Hee/PZvnvzTJ9Def41/Hhfj/8U7Hvzk99//03/66Geej6qPPPTbL9z/4lN/9y/PvetH
P3jPex/aXXth9+hjuy8+uoOMrFd/ePcf7e7BuNjdhSH8tt3QeOzvX/7HH/zXXz37qa/87MP//uAnntj97Fc4/fRTzzz6S0TH
W7sneOPJ7lWPa29+y1vvufvtd1+/+bZ7r9+4eXLvjZPTm2fnk7fe+/b7rp/cPL1+cnJ2cn42uXlydn4+OT2fTKez2fzGyfnk
bDKdnU1nc/i3uHEGK+ewNMfZ2Xy+mC0Wy8VyuboPdsL0+WxxPsX5xVJX5vBZrdardXTf6dnk+unZ9HQ6nU+np5PZHPdMgM5k
Pl/iPqS3XMH+9U0gA7OLyWKBFNbn0/kCdyyI1DrCtQXsXMLzKlrHM2QFC+soiqM4jm/AATx7NpsvZ3geNuDZ2XK1xjPTJZ9d
0PkoxjU8u+LzyWSxXC/Wq2gOci+BPu7j9ZjWcW4N3/iJEvhGpkkCT0mK/92YnM/P5rPlZM58JyD9fLVYk/xA6QRtAHOT5WI9
A0mWJP4SyADFmOwB2qEEy2gVk2oRriDv6XQxhWOgHZyMpiApaQDioTSg2RrORHh2JZJHIilKtyTFYviHOixRX5B7HbPssBsk
iJIVfNaJO8V6pdk5cEWKaBewRbJguZIV8QDqa7QXnU1joAQn4RRQjGkmTTKkl8J3mpGgEZAgpdPFikRJ9RAag94TIRIhgzTD
5zTLcjwbrMcsoq7rPH4SeNd5/GR5XqChpkswFLlcuaEiqHxESkei9hL9EMWqGYoM0qR2mawY23eyWprSM4kKroANCzoORorI
CBlvz/IVb88ikTQiPbM8EUnlGHxIGTqWZRkeTWU72DPHTwoHiCt8p3lOx5cseESc2RGR2Ip1VrHRmTSBTkoTKz46mkTLA9Y5
25SELBbqDaKcZSpULMIInyxGIUlLEK9g37DYTmBgh6ZYJ2oOFkPNAVQS/5VEyAuklxdFKcuxsEBR/WUSQN6zIi9hGZ4KeC7K
vCzKCSQUpkg8B3xZU15RHC85zdSSK84qNeSaZ1FUsivmFHznssz6ZjnGOIUlR2vmohW/c7YkMAIvLMkKSbZSH4kxgCuQ1FCJ
OSdUyThOJZDIPIlGPKjaNxzFGK+gYVAxsjo6CXaFMZgkgQ/irtHT0OiyTWlnzgdoZz2Fn6IskTWZoSCjIBcIBPBJoq8ZuioQ
GM6Jzuq4jB1ZlvItxCvUHneUIdMKz8FXWVX3np7NTmcIx/MlQjWUnBVkLAEnAB4CdCTQjIBH+KDAeD6ZIybO5ivAk2hOVSVW
dCSEIwjmM0BQMRV8CI6eg6tXq3gRrRMJM0I/xIZ1LPgLvqYpH9tQooiAmiF7RQDPMG2BlkMkmxNix7MVoD3GlQI2ohu4ey0g
K5EjGCuRs2a8W7EUWewQNeUQkRCm4O7gq4IlSxEJGltARFlkx1rgz4Y4BX5E4ZrmsQSiC3FcFSgZggaLhEUaRCGhDedhXqC5
E9UIIQbpM1jleWyxi8gkPEuKFTaNONYtE43pNIQXOkPoQjELMRJxzwAQEpOiYjaEjNileUr6ZarYkmBA9oTmkpwXQEgE+13p
SMhYDBKa/qmzlWjRSVi0DW+ltIt9G3e2RjGjkexCbXIfY8iCeRZYI2driEQikKVbWMwoyIictmH2pgJAKhGbnwAeKy8EI5Bl
9nlBAEi+IWlYmILOM/AjEkgpgxWSAacZWkoVRcGmI4lFm5IUImMWKZcWopL7VEr4h7oLiFk0AhWIRRmwKGmxw1G/GL2qyZy6
QWh+oVFccivI1X7NMYP1ggqFNhZQyDSYuBOJbeeRUnNGmeUn8wJRA2AgSrlFyLRLI/IYYHgkLBnrhEElGYg89EOa9+MOFEFQ
oIYnQ7hk6EPRsO5plMdUjmwxIryQmqesNDSoZojDg/hiHjEBZS5M4tRKSC0J+z2EkVIKJHJxUZt6la4gDgNBu0QlYjIJ57DE
J5c/Chc1OzclGsoEM6mPMsSV0khi00YxmQFJpC6QmTZGI+VgLrFNB8Q6tNdbgIgkO+UlRynuxSguIOaoZohXC7Ycd4H2RVqr
sFxjakgOMQ4oJzYZl3GxmHBK/HzidNJsohc+RAmC8km+CH9dpAMVfpCkiAML+BbmUi21x3kns95RJyjWEHyxs1LuPVAgsj0Z
ulD8YjtL1XBuydkKstV3SeIBItYNDiBiwWYS6ChZW+7bEvK7xI+6neFO/Oqb3HNG7kxpncGmA1sRIwWag86oMo4/fqFYIXPj
Id6tuMY7xOCMhJX4BQngF5xBTyQK3WRtMXjGQrM1/ACSNMt9PdhYFACFmIoEEhT3NwshCAnexjs1Dv25nAlVpEHpy0vJQJGn
ts47Fi3Yorbv7Nu6lJVaYlQswyyZDzNQU3ui1bm+gEi1nIBR44pnZxYZ5kvahlMVExA6JZ2p6xVdeKQv5QIiF0W5GHMF4CZQ
Gqsl9jZ8XYUVBVXbnQhO4P2BIVvug2lmV4IX/hveMa7ex/isqB2uMTrZbkESS5c1IEq5/NoEz7X6K1/O2YB2plDtZvqUK95B
wJr7WZMXHp4x3IrDMl3irNc0dmDpAbaXhOJzDlKKstIjyhAoSSGOpztBnEg/oMoTCEorwIBRxHLnFNt4hZJdkiv45V5LlklG
Uy9ti00q+70s5ycumxavsKyR54Kyltu9jKCaZFKDuxbm507eVNKxi0SeIFKVCqo2rin0OIUM1GsiMRVW2zIy+tEZldnHHytY
6cCBA67s4hRtJBRxQFWUPb1qhhnObkUDnHe3b6bM+hVZKE5pwyVwTekiWYoDIyefUikcJjkmttLifyiTL6qtwnZKzVDzF2ES
4qIlxDIwx04hZ7AU20iAE3T6GgaGclzhYC3slNGgULKnVtSkV1iAGTZzLaLXCqf0w03skFDbUyn2zsr48w1nBPWTndTwS5w2
l4Iw+qtGxeiPBUmLnVuXTsuLNcIHPcQls5TCxmAhgcMFhgteKXOlVoy6XmtPmMsvTpJPtgPxRE9c927TqrtHW+kA1CTD1Lt4
laAruJdkhVyZhr0tzWEudrOJW3RC1/UEpa2qlc2o2otJqvt5J1NzLy+8dLBZxtx6ATYUcpVWcuFHjTlfOCuHGuI6jXX+6wI5
Vy10tbRxzDs1tsteJFMoVy6QE9uE9fU9rq5Neats7uwb6Kq8Mt9WNpGLnpq02aePU5KrbkOQqaQezfMivoccywF+Prfc5+Zy
nYg51FJOVW054Z/cd4ZIVSt9OuEE69BWqYVSRwH35Y0o1fKtlwiuAqX96aLkW4G9yWh9KNUc9k7V82XFuFwKHhcKGOLKMAhK
xRM1rZdyHLCepkUPbzXu/cqgUc69rLq0YzM1VVG5mC+r2rdqWQ8ckJHkYpOSq1fWrTc1mcdVJhGc+zRtrL2yoR16Xbg4tcHj
EbD5R0J58deVEM/Urnuv9Z5SyanaUair3nF99vcObuiNkh1eKjzVZTUsYUCBjKU1py46Vw8uKLVTxp4tq2pAmtxlJ1qClXQ6
HdCgGlJqjj/Pyi9leeruEQn/wFHg3QCfqO31fnhxP0JylGRFHvxKlznIvOoXvZoirHJlWhqZ0EY5p5NXMLz64aqzf4TbIYq5
uuQwKDldBGEkMmS3c5VNXgnK3O73a46FW+6KXKhWgaW9Xd3hUyMjODrWg/JYHY9KLykEPurKnauq6sqjr3hcM5vLDY1L+ebR
Xm6C987q5tBoO0uHd/q82svtngbw2cu4hIGzW3reywbc28LYbrfyfqnvNOOt04y3TiT4wY69HtT1C37nPXt/fe+tE429XRcp
eX0vE46frqF+rfzHVDb9dxmPbHmepddl1g3V8VdxBY5uto/Af/DW4tfmYo/Tqi1x2tI5/ru52ND6xp5uB07bVTrFp63E5Lzt
Rk63wEl2kepipZYlQL/sYR98tiD1pt3DI81uxSXgbWSFxzBo0GZIFk0KXHEGXuBhe7EnKqQUkW5h8wY5Iq/NvkUjUihuYWPL
79sNnyaSfmhu0WUtMgMKqAsEG4hFhPF5Q4piYLYoIHLa4uwe/3G44W4iB/qAQy7RX6g/RvYlBeCeSEM00CpR37NwIPCWWMAD
nmOp0L70B+NngyYnHVkr1JAdilK3knJA/YIIolgbYnhBf5kgGggNh0TIfvBuiDf6dvMyTD+yR+fieVD9JcobVBj0lKADYTWb
WOTbMNWSzW6jrdHx6BKgf7Fhm+zJcfCN/DfkUUw6jgOyEZoDXYhqAejgM0bLS5cvtWyx7SWFA23ft2SXLblzc5uIkNvYdqg8
vZGTLzj8WwpgZE3WaLfkwm17QQEIWpEh0agoIjqmbcl6kuTEm2O0xUARKABBMbrpAHqPQk/P4zZRHSOYnIzhRJpv0asbshXl
D6pwwWmD0b7HiN3zfrT9njbu2S9IQqxFWrB/9y3JuRFn7CldkTUZfU8Go+hhzUlUQiVOBBbVZfKGPEQk2MEkLi3iAlqNw2jD
EbLnTKK8ui2xQdnBR0h64rdpb5MtyKwtW5wCA42GsX+bJLpFfPYUinje7Mmmm71EGKMNZzApZfOGA4LShny6FQUJnTYMaC2n
54ZEv8UZ07KFyXxbpkrqmdYbwcs4XqthfMOaOzG1eTXM/u/awXjy9Y1iLWNozW30394AXc2xV/NGGtgcnhWTGJXIBPvNgMje
viGzd8+Zjqr+W+idVxbt5o2LWHOIyf830DO/N3L6kWOO51w/OA++eIFvXn/bGeZjBleM6SSKnzLH0sC8phBjXu3B0FGefc0R
kU148oAprhb4FYK9MYOQbXrmPIBhHeY935rXLc/M1T1DRzlj/BBkkO77xK+Zxiu9JvCOOVrW/HXjxffRsnTQZrb6mH7em1A1
E1YNe8YM1BMziBqHNLq6vpvXrcA3r3hL074Bo3ltDjeHYtiEa81w1DfOZc0xdo2/3LSHOperNGwGIsTXZVhAc8xezUFrhFk2
0P40vRqCc81xZzV3ZpaOO0SFphnM08a9BxuaOwmW5kCZ76a5GfKPaVnlfvIFipkD00Zmmqanr+lpK2BiDpfxEARd++wDE/1r
LFEX102/zW7s30b2NU0zgEFhCJrOrDFDJr0SrEynKhvvWGOM8dJOGWhEGmfSppeIQdw2vordJG4O9jnHrhFHymNHkSHIN50o
CLtDc+D60zWtd8nSumeC2eB2ZYzfB5lOxisFE8hhOhYwvb7FDJZWI+U/FDK8XHutgetpzJELZe+OaAa6kbbfKxnTdql7SWaM
ewh91msmjYcRxjdyAB4mvB/4gusf49M2flNkjvj9SBT1ANwEDnZWMNYzgbF8X3Qa1DA8u77oyt6qScUW/QY7cHkz1NAdbsqN
a/IcJ+Nb0/gg2mVvTBj1pttydbtAY/eqNgdUa7pY0QSd7oAqTetfX/ybmfGuJ0YxPkg7E6aCC14TBlc3WRxBpmpCyAnrh+l1
FMZ0ocME9nbPxnRixUgNNF5/3ph+qHV+fWscQyqVfX+FWT5wzTb+3dsK5rs34NGpSKZzobG11aZy07bm0M2+CS7e/jXHlm4H
Qa2DTPk0V/bDpndtMEf6sV6j2xxpxrxc6ZE2/YLdEyEwe+fi51lrIFCPXbGNGchH0zG/h2+mF18maHP1guqOGAsnGlVBlmi1
MB0MdCBkrGtb1754WWn835ndBu8G7ELCK9menmGqhRW8W8y9kuPdVv11Y0LMOfxDkG8LCyHGDHR65o7aJONDV997d/a/Iu5o
XBvHOMYxjnGMYxzjGMc4xjGOcYxjHOMYxzjGMY5xjGMc4xjHOMYxjnGMYxzjGMeV43cXeED6
        """
    ],
    [40000, 2596274, [523869, 254223], [[4194304, 3269184, 2957149, 2530690, 2957149, 2269157, 2380054, 1996672, 3269184, 2355345, 2269157, 1854344, 2530690, 1854344, 1996672, 1597742], [4194304, 3007693, 2545393, 2117074, 2545393, 1642610, 1767128, 1221532, 3007693, 1716453, 1642610, 1107136, 2117074, 1107136, 1221532, 667384]],
        """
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
WV5de0mH3s8b2iuZK9Uc6Yz6G+sA8tqzs9tXbz1j2ZccgZXvQpmRpaRMBrgd7nYYU6YBbEtOtFRsF+mk5pUbVfTWAozz/Bl0
/Nn0eQEzpXkTsWoFWb+Dut01ZAGFLOk6agAG6EaqXwBAK6AEWI/iFRFmlzbpNZK2VG09aQWCFdOfoJsR4oVdUuPgIvZBhgja
+pyAFmCr6uERkMxZbh7vnGROtHIfjVbWYMbFo0txJn/PTwBbKk2wLgz6NRfslt3uB1MRzu67keiVXBUWIrBaU8nlHszBj9FX
dptkaNsTwuLtGCRcPFA3ph3AZB7Or8cNUGPwoIbS0cfjEkJHHvNDc+Fn6UG/zkbEHB3OBlj3eemOVKrlujqCerFww3VlfkTr
6dV4VZaZOsT4JFJ5M9oI6LEAuLC1kU6ZDTXYAGL/uCFfw5EOUuH6+xIArvwsAJ6hLEAkUaCpeIgAIb+AEIDDVFQXAN/+NgYY
BOAQ8YONwPe9AcY6AXnQ4/2ATBdAWvZ/lwXYbWHN8RvwTPGpDGXXQ/Tm6hT0CIwQ5cMUxB3xZDZS56QBHCZCdfckA95wAMtF
A9kAOYADAPAJNoLk72kRkNis5VfFvaL38O6ZbUEbbqZ+5S8oMKhiFSg8ZyYKUC1UYdW3EOAF5FsaAjgBgHGAUAgPuq82wISJ
svm/3qSA/4M+xQGMmwW/s00AnpgxoAm3u55JAHGU9usqEG1mAiDACfD+jwT5/6qz8mBZr6L+hZfzvlIpOsG8LG+5d/btm2+u
FJElKJcAYY2EhDUJcAsIQgkxBS5TQeVKSYIBImtBRAIIFET+YBFSAgWIFMFSYCwXoNQqWZRCKcBRSKYUqfF0/7rPOd9s776w
z33zZr6z9OnT/etf9zlzv2/f9h3/2fXvD/Ksj93x7hdOPjH525texk8vg6gPF/e7+etPet0Fn7jlTTvT+Ssfd+Xlz7/Pe2/5
wBV3PfQLz33NP1//7c8++2fe8433/Gav9q8vftfL//O2d9a3u5Mv3vb5q8+6uHnD31z/yj/+6pm/9N0//fO7vPnlnY//3Ze2
v/bRKy684HN3+5cvXf2V8c69/uQVT7zqyqe6ez70s0fuuMd3nnfd1Y981usfcsnDrzt68yMe8PYP33TZDc95+nd/7YL7f+JJ
D84u+4/nXnTBxX/Z3z166eU3Dr/7je6fXfX2Zz3giqc98L+vvfhhnz/r7//x8jOfcNlXX9n/5LW/7g3/8Ml73/eIax9y6T+9
4zde8+C3/tG1X/vKXd74+t95y+jdVzz0muuecPdbf/8Fd7v8nLNv+re/fuG7XlVc+cyv3/rtj3zwtR960NW9d7zu2ec953+f
/5n3vemXX3PT49/8kUc9pnvx5C3P3HnypfeY/Or55fuz99862furN3z6Cz//B7tfvvBLv/vY1s33vveFn3rKv38hu2PwkTM+
d+UDH39N8ZT7P/PWx//fJV/82vte8taXXnDjK7Z+dvtNz33yFRc9+thVL62fOd16+0sfdezB99/6ZHv7lv+65Z2T61/wuOfd
95q33fd/zv/wYy6Y3OdjH/iLyT0nH51MXj6ZnHGk8bDrG6++cuexj/viHTu1Dz15+rZHP+i3Lz3jJS86+9xjb/zQHz5s+HPv
2Ssm5a2Tb37545/65rWffsMTn7o3+egNP33z5DNPuvEZkxf9Frvw+mdM7PWLl7z/she9rXzsRU9/VfvF593r/A+++o1XPuVp
k4sf+ajitU/oP3HS3Tt/chUP/Iff+5XJsy58zuS6p/OTNO1OJrdNTuGV/dRdz7j73c8+8+zzzjpy9nlHjx059+ixo8dPbNGR
I+ecc+y84+f4p2Mnjm8d9Y0nto5vbde267X6ucdObJ3Y3q6d2K7Vt+v1xrnHfc9WrVZvcGvNt9QbjWaj2Wyd40f6QVu1BnfX
m81mjXtarZb/3mrzX4dnn338RO14rdbYrh3frjVqfqpfp7ElY5vtRoNHt9rt9nlb2/UtL8f3tOq+Z6vGKzVbDS/H/+ts10V6
u9n2z51O1z/KPN/V7XS7vXN5vp973MuoNZvtEzUe327XRRk/37c1O+1Ow89o+xksi+e2dP5Ww2vjW+r+3fRtGNf1/d0e9/t1
u/65x+9Or9dv+/au/+R3r9/vn7u1VT9RrzW36o0Wy2ZdZIdYp3N0e7ux7dtYj3q71Wn6vrbfTUekBnv4npZf1+vckfV5rR5P
bTa8sdr1Vquz7TVtiYaYqzsTjVtdaN5RTVm7pmys6//5Ub2m7rfdhe7S1e30/Ey/Vrdvs3RfgxO8D79evQW7q/16YjeWLnI7
uppI9dbgEb7Ff/dSeiZLFO30VPG+d4+IkKnc3YbIdo8n9gdiYv/pZQ76g8GA56K/h/4uxPJ331/YPH73/HOX/eI/+T0oioIN
td1sdRod3rKs5oe0AAKRzK5WVVuCAtmZF9tow2odXVqs6Ns7QRVWFVN5OT+dDdrQ6c0OpnbUEC0MH3T8uzfoF9Lud+g36p+K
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
        """
    ],
]


if __name__ == "__main__":
    certify()
    bound = F(four_layers(50000, exterior()), DEN)
    print(json.dumps({"interval": [str(P), str(bound)]}))
