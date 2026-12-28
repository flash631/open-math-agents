# SPDX-License-Identifier: Apache-2.0
# Modified by flash631. Independent switches for shared middle arcs,
# local spending limits, distant pairs and corrections for dropped sites.
# Adapted from green87945 #370442 (4677dd422a59b2f0fd5321b53eab299cd3d4820b),
# FMP-engineer #344376, Cameron-Lyons #334300 and nikcron #262674,
# lefttosolve2/open-math-agents.

"""Bound the bond threshold of the simple cubic lattice. See README.md for the proof."""

import json
import sys
from fractions import Fraction as F
from itertools import combinations_with_replacement, pairwise

import numpy as np

# Charges in ten-millionths of a natural logarithm.
LOG_UNIT = 10**7

P = F("0.23")
Q = 1 - P
CHORD = 15
BASE = 12
ALL_LIMIT = 1036000
TRIPLE_LIMIT = 316000
CREDIT = 45200
SCALE = 1 << 28
PAIR_GUARDS = {2: (6, 5), 4: (6, 3), 6: (4, 3), 8: (3, 2), 10: (2, 1), 12: (1, 1), 14: (0, 1)}
TRIPLE_GUARDS = {3: (5, 5), 5: (5, 3), 7: (3, 3), 9: (2, 2)}
STEP = np.array([1, -1, 64, -64, 4096, -4096], np.int32)
MOVES = np.array([0, 2, 3, 4, 5], np.int32)


def floor(x):
    return x.numerator // x.denominator


def ceil(x):
    return -floor(-x)


def score(x):
    # Floor a dyadic lower bound before taking the first eight positive terms.
    y = F(floor(x * 2**54), 2**54)
    assert 0 <= y <= x < 1
    return floor(LOG_UNIT * sum(y**k / k for k in range(1, 9)))


def check_centres():
    """A shared middle arc may be replaced by independent switches."""
    count = 0
    for m in range(1, 6):
        for n in range(1, 6):
            for t in combinations_with_replacement(range(1, n + 1), m - 1):
                h = t + (n,)
                # Starts and finishes both run from latest to earliest.
                # The last open row contains all earlier open rows.
                rate = P * sum(P * Q ** (m - i - 1) * (1 - Q**k) for i, k in enumerate(h))
                cols = [[] for _ in range(n)]
                for i, k in enumerate(h):
                    for j in range(k):
                        # Closer finishes lie to the right, closer starts above.
                        a = k - 1 - j
                        b = sum(x > j for x in h[:i])
                        if max(a, b) < 4:
                            cols[j].append((i, 1 - P * RATIO[a][b]))
                trial = F(0)
                for mask in range(1, 1 << m):
                    f = F(1)
                    for col in cols:
                        prod = F(1)
                        for i, y in col:
                            if mask >> i & 1:
                                prod *= y
                        f *= Q + P * prod
                    d = mask.bit_count()
                    trial += P**d * Q ** (m - d) * (1 - f)
                assert trial <= rate, (h, trial, rate)
                count += 1
    assert count == 251


RATIO = [
    [F(j, 1000) for j in row]
    for row in (
        (1000, 812, 642, 412),
        (812, 614, 446, 217),
        (642, 446, 270, 110),
        (412, 217, 110, 0),
    )
]
assert all(
    RATIO[i][j] == RATIO[j][i]
    and 0 <= RATIO[i][j] <= 1
    and (not i or RATIO[i - 1][j] >= RATIO[i][j])
    for i in range(4)
    for j in range(4)
)
check_centres()


def arm(u, v, s):
    """Avoidance factor at a leg and the number also sharing the middle."""
    return Q**u * (1 - P * P) ** v, s


def price(d, x, y):
    a, s = x
    b, t = y
    return score(P**d * a * b * RATIO[s][t] / ((Q + P * a) * (Q + P * b)))


def prices():
    """Rounded logarithmic charges and upper limits for sums at a leg."""
    chord = floor(LOG_UNIT * sum(P**k / k for k in range(1, 25)))
    assert P < F(1, 2) and chord < 3000000
    assert 0 <= 2 * CREDIT <= TRIPLE_LIMIT
    assert chord >= 2 * (ALL_LIMIT + TRIPLE_LIMIT - CREDIT)
    # r other sites of the walk border the middle of a distant pair.
    for r in range(5):
        v = min(8, 4 * (4 - r))
        assert price(2, arm(r, v, 0), arm(r, v, 0)) >= 2 * CREDIT
    tables, budgets = {}, {}
    unit = arm(0, 0, 0)
    for d, limit in [(2, ALL_LIMIT), (3, TRIPLE_LIMIT)]:
        sums = [0]
        for k in range(12):
            a = arm(k, 0, 0) if d == 2 else arm(0, k, 0)
            val = price(d, a, unit)
            sums.append(min(limit, sums[-1] + val))
        assert sums[-1] == limit
        budgets[d] = np.array(sums, dtype=np.int32)
        inc = np.diff(budgets[d])
        assert np.all(inc[1:] <= inc[:-1])
        # Full price before any per-leg limit. The last three indices
        # play the same role at the second leg as the first three at the first.
        table = np.zeros((7, 9, 4, 7, 9, 4), dtype=np.int32)
        active = {}
        for u in range(7):
            for v in range(9):
                for s in range(1 if d == 2 else min(v, 3) + 1):
                    active[u, v, s] = arm(u, v, s)
        for i, x in active.items():
            for j, y in active.items():
                if j <= i:
                    table[i + j] = table[j + i] = price(d, x, y)
        tables[d] = table
    return chord, tables, budgets


COST_CHORD, PRICE, BUDGET = prices()


def distance(x):
    # Signed base-64 digits, each coordinate in [-31,31].
    a = ((x + 32) & 63) - 32
    b = (((x + 32 * 65) >> 6) & 63) - 32
    c = (x + 32 * 65) >> 12
    return abs(a) + abs(b) + abs(c)


def adjacent(x):
    ax = abs(x)
    return (ax == 1) | (ax == 64) | (ax == 4096)


def prefer(V, i, w):
    """Conclusive comparisons in a possibly truncated prefix."""
    actual = V[i + 1]
    da, db = w - V[i], actual - V[i]
    aa, bb = abs(da), abs(db)
    value = np.zeros_like(aa)
    if i < 2:
        return value
    for k in range(min(i, 6), 0, -1):
        last = V[i - k + 1] - V[i - k]
        axis = abs(last)
        side = np.where(da == last, 1, -1)
        value = np.where(
            axis == bb, np.where(aa == bb, side, 1), np.where(axis == aa, -1, value)
        )
    a, b = adjacent(w - V[i - 2]), adjacent(actual - V[i - 2])
    return np.where(a != b, np.where(b, 1, -1), value).astype(np.int32)


def neighbours(x, y):
    """Each common neighbour and its input row. All arrays are batched."""
    a = x[:, None] + STEP
    r, idx = np.nonzero(adjacent(a - y[:, None]))
    return r, a[r, idx]


def candidates(V, i, j, d):
    """Simple bypasses, excluding all vertices of the supplied window."""
    a = V[i][:, None] + STEP
    r, idx = np.nonzero(distance(a - V[j][:, None]) == d - 1)
    w = a[r, idx]
    good = np.ones(len(r), bool)
    for k in range((i + 1) % 2, len(V), 2):
        good &= w != V[k][r]
    if j - i == d:
        good &= prefer([x[r] for x in V[: i + 2]], i, w) > 0
    r, w = r[good], w[good]
    if d == 2:
        return r, w, w
    pos, z = neighbours(w, V[j][r])
    r, w = r[pos], w[pos]
    good = np.ones(len(r), bool)
    for k in range(i % 2, len(V), 2):
        good &= z != V[k][r]
    return r[good], w[good], z[good]


def leg(V, i, j, w, z, reverse, d, full=False):
    """Count overlaps and, in a full window, list possible earlier payments.

    For a refund we may see only part of the original price window.
    Count only tests guaranteed to have succeeded there.
    """
    a, step = (j, -1) if reverse else (i, 1)
    left, right = (PAIR_GUARDS if d == 2 else TRIPLE_GUARDS)[j - i]
    lo, hi = i - left, j + right
    W = V[max(0, lo) : hi + 1]

    def definite(k, arg, rows=None):
        # Would the original local preference test have allowed this move?
        # Zero there allows it. A zero in a shorter window can be ambiguous.
        if k - lo < 2:
            return True
        start = max(0, lo)
        index = k - start
        B = W if rows is None else [v[rows] for v in W[: index + 2]]
        pref = prefer(B, index, arg)
        return pref >= 0 if lo >= 0 or index >= 6 else pref > 0

    if full:
        assert lo == 0 and hi + 1 == len(V)
        earlier = []
    u, v, t = (np.zeros_like(w) for _ in range(3))
    for g in range(2, j - i, 2):
        k = a + step * g
        hit = adjacent(V[k] - w)
        if g == 2 and not (d == 3 and j - i == 3 and not reverse):
            hit &= definite(min(k, a), w)
        u += hit
        if full:
            rr = np.flatnonzero(hit)
            if len(rr):
                earlier.append((rr, min(a, k), max(a, k), w[rr], w[rr], 2))
    for g, (guard_left, guard_right) in TRIPLE_GUARDS.items():
        if g > j - i:
            continue
        k = a + step * g
        start, stop = min(a, k), max(a, k)
        rr, m = neighbours(w, V[k])
        if not len(rr):
            continue
        ok = np.ones(len(rr), bool)
        # The original overlap test inspected just the intersection of
        # the two windows. An unseen site can exclude m only if within reach.
        for h in range(max(lo, start - guard_left), min(hi, stop + guard_right) + 1):
            if (h - a) % 2 == 0:
                if h < 0:
                    ok &= distance(m - V[0][rr]) > -h
                elif h >= len(V):
                    ok &= distance(m - V[-1][rr]) > h - len(V) + 1
                else:
                    ok &= m != V[h][rr]
        if g == 3:
            if reverse:
                ok &= definite(k, m, rr)
            elif not (d == 3 and j - i == 3):
                ok &= definite(a, w[rr], rr)
        same = m == z[rr]
        if g == j - i:
            ok &= ~same
            aa, bb = abs(m - V[k][rr]), abs(z[rr] - V[k][rr])
            worse = np.zeros(len(m), bool)
            for h in range(i, j):
                axis = abs(V[h + 1] - V[h])[rr]
                worse = np.where(axis == aa, False, np.where(axis == bb, True, worse))
            ok &= ~worse
        np.add.at(v, rr[ok], 1)
        if d == 3:
            np.add.at(t, rr[ok & same], 1)
        if full:
            h = rr[ok]
            if len(h):
                ar, br = (m[ok], w[h]) if reverse else (w[h], m[ok])
                earlier.append((h, start, stop, ar, br, 3))
    if full:
        return u, v, t, earlier
    return u, v, t


def charge(V, i, j, d):
    rows, w, z = candidates(V, i, j, d)
    out = np.zeros_like(V[0])
    if not len(rows):
        return out
    X = [x[rows] for x in V]
    m, n, a, first = leg(X, i, j, w, z, False, d, True)
    r, t, b, last = leg(X, i, j, z, w, True, d, True)
    assert np.all((a <= n) & (b <= t))
    assert np.all((m <= 6) & (r <= 6) & (n <= 8) & (t <= 8) & (a <= 3) & (b <= 3))
    val = PRICE[d][m, n, a, r, t, b]
    for u, v, earlier in [(m, n, first), (r, t, last)]:
        # The crude per-leg sums often suffice. Only inspect individual
        # earlier prices where the crude cap could change this payment.
        p2, p3 = BUDGET[2][u], BUDGET[3][v]
        need = val + p2 + p3 > ALL_LIMIT
        if d == 3:
            need |= val + p3 > TRIPLE_LIMIT
        if not np.any(need):
            continue
        sums = {2: np.zeros_like(val), 3: np.zeros_like(val)}
        for rr, start, stop, x, y, kind in earlier:
            sel = need[rr]
            h = rr[sel]
            if not len(h):
                continue
            if stop - start == 2:
                bound = BUDGET[2][1]
            else:
                bound = refund([s[h] for s in X], start, stop, x[sel], y[sel], kind)
            np.add.at(sums[kind], h, bound)
        p2, p3 = np.minimum(p2, sums[2]), np.minimum(p3, sums[3])
        if d == 3:
            val = np.minimum(val, TRIPLE_LIMIT - p3)
        val = np.minimum(val, np.maximum(0, ALL_LIMIT - p2 - p3))
    np.add.at(out, rows, val)
    return out


def refund(V, i, j, w, z, d):
    """Upper bound on a previous provisional charge, before its caps."""
    a = leg(V, i, j, w, z, False, d)
    b = leg(V, i, j, z, w, True, d)
    return PRICE[d][a + b]


def chords(V):
    """Chord cost minus refunds for shorter intervals inside this chord."""
    n = len(V) - 1
    result = np.zeros_like(V[0])
    rows = np.flatnonzero(adjacent(V[0] - V[-1]))
    if not len(rows):
        return result
    X = [x[rows] for x in V]
    cost = np.full(len(rows), COST_CHORD, np.int32)
    for rev, Y in enumerate([X, X[::-1]]):
        # A provisional shortcut uses Y[n] as the internal vertex next
        # to Y[0]. It cannot have seen Y[n] in its guard.
        top = np.zeros_like(cost)
        pairs = np.zeros_like(cost)
        triples = np.zeros_like(cost)
        for g, guards in PAIR_GUARDS.items():
            if n - g <= guards[0 if rev else 1]:
                continue
            possible = adjacent(Y[n] - Y[g])
            if g == 2 and rev:
                possible &= prefer(X, n - g, Y[n]) >= 0
            pairs += possible
            sel = np.flatnonzero(possible)
            if len(sel):
                prefix = [v[sel] for v in X]
                i = n - g if rev else 0
                top[sel] += refund(prefix, i, i + g, Y[n][sel], Y[n][sel], 2)
        for g, guards in TRIPLE_GUARDS.items():
            guard = guards[0 if rev else 1]
            if n - g <= guard:
                continue
            r, u = neighbours(Y[n], Y[g])
            good = np.ones(len(r), bool)
            for k in range(0, g + guard + 1, 2):
                good &= u != Y[k][r]
            if g == 3 and rev:
                good &= prefer([v[r] for v in X[: n - g + 2]], n - g, u) >= 0
            np.add.at(triples, r[good], 1)
            h = r[good]
            if len(h):
                i = n - g if rev else 0
                ar, br = (u[good], Y[n][h]) if rev else (Y[n][h], u[good])
                np.add.at(top, h, refund([v[h] for v in X], i, i + g, ar, br, 3))
        cost -= np.minimum(top, np.minimum(ALL_LIMIT, BUDGET[2][pairs] + BUDGET[3][triples]))
    # Reserve both reverse radial budgets when the other end of the
    # provisional interval may be more than 14 steps from this chord.
    if n > 7:
        cost -= 2 * (TRIPLE_LIMIT - CREDIT)
    assert np.all(cost >= 0)
    result[rows] = cost
    return result


def reverse_refunds(V):
    """Reverse roles with total span at most 14. Longer chords need only a top-up."""
    n = len(V) - 1
    rows, u = neighbours(V[0], V[n])
    X = [x[rows] for x in V]
    out = np.zeros_like(V[0])
    for g, (left, right) in TRIPLE_GUARDS.items():
        for Y, guard in [(X, right), (X[::-1], left)]:
            if not guard < n - g:
                continue
            good = adjacent(Y[n] - Y[g])
            if g == 3 and Y is not X:
                good &= prefer(X, n - g, Y[n]) >= 0
            # A visible second interior outside the guard pays via a forward chord.
            for k in range(1, n, 2):
                good &= u != Y[k]
            if np.any(good):
                A = [v[good] for v in X]
                ar, br = u[good], Y[n][good]
                if Y is X:
                    limit = refund(A, 0, g, ar, br, 3)
                else:
                    limit = refund(A, n - g, n, br, ar, 3)
                limit = np.minimum(limit, BUDGET[3][1])
                if n - g > 7:
                    limit = (
                        (limit.astype(np.int64) * CREDIT + TRIPLE_LIMIT - 1) // TRIPLE_LIMIT
                    ).astype(np.int32)
                np.add.at(out, rows[good], limit)
    return out


def projected_refund(V):
    """Cover a gap-seven chord and gap-nine detour using 14 of 16 steps."""
    out = np.zeros_like(V[0])
    for rev, Y in enumerate((V, V[::-1])):
        rows = np.flatnonzero(adjacent(Y[0] - Y[7]) & (distance(Y[14] - Y[0]) <= 4))
        if not len(rows):
            continue
        X = [x[rows] for x in Y]
        a = adjacent(X[9] - X[0])
        if not rev:
            a &= prefer(X[5:], 2, X[0]) >= 0
        else:
            a &= prefer(X[::-1], 5, X[0]) > 0
        # guaranteed counted pairs
        u = a.astype(np.int32) + adjacent(X[11] - X[0]) + adjacent(X[13] - X[0])

        # The other internal vertex must be adjacent to the chord end
        # and within three steps of site 14. Sites inside the guard are
        # excluded. Earlier visible sites give a forward refund instead.
        z = X[0][:, None] + STEP
        possible = distance(z - X[14][:, None]) <= 3
        for j in range(1, 15, 2):
            possible &= z != X[j][:, None]
        count = np.sum(possible, axis=1)
        one = PRICE[3][u, 0, 0, 0, 0, 0]
        two = PRICE[3][u, 1, 0, 0, 0, 0]
        out[rows] += (count >= 1) * one + (count >= 2) * two
    return out


def incremental_cost(n, V):
    """Contributions using this full window of n steps, charged at its end."""
    out = np.zeros_like(V[0])
    for d, rules in [(2, PAIR_GUARDS), (3, TRIPLE_GUARDS)]:
        for gap, (left, right) in rules.items():
            if left + gap + right == n:
                out += charge(V, left, n - right, d)
    if n % 2:
        out += chords(V)
    elif n >= 6:
        out -= reverse_refunds(V)
        if n == 14:
            x = projected_refund(V)
            out -= (
                (x.astype(np.int64) * (TRIPLE_LIMIT - CREDIT) + TRIPLE_LIMIT - 1)
                // TRIPLE_LIMIT
            ).astype(np.int32)
    return out


def recoding_table():
    # The canonical basis scans the word from newest to oldest. A fresh
    # last step selects and possibly reverses the new first coordinate.
    tab = np.arange(4096, dtype=np.uint64)
    out = []
    for s in map(int, MOVES):
        block = 0
        for k in range(0, 12, 3):
            old = (tab >> k) & 7
            shifted = np.where(
                old // 2 == s // 2, (old ^ s) & 1, np.where(old // 2 < s // 2, old + 2, old)
            )
            block = block + (shifted << k)
        out.append(block)
    return np.array(out, dtype=np.uint64)


def extend(w, j, length, recode):
    new = np.zeros_like(w)
    for k in range(0, 3 * length, 12):
        new |= recode[j, (w >> k) & 4095] << k
    # The newest direction is 0 and takes the low three bits.
    return (new & ((1 << (3 * length)) - 1)) << 3


def walk(w, length):
    origin = np.zeros(len(w), dtype=np.int32)
    sites = [origin]
    used = np.zeros_like(origin)
    for k in range(3 * length - 3, -1, -3):
        s = ((w >> k) & 7).astype(np.int32)
        sites.append(sites[-1] + STEP[s])
        used = np.maximum(used, (s >> 1) + 1)
    return sites, used


# Round the number of possible previous triples up to one of five values.
TRIPLE_COUNTS = (0, 1, 2, 4, 8)
TRIPLE_CLASS = np.array([0, 1, 2, 3, 3, 4, 4, 4, 4], np.int32)
assert all(TRIPLE_COUNTS[k] >= v for v, k in enumerate(TRIPLE_CLASS))


def contact_data(V):
    """Four bits for each end of a word and each possible radial direction."""

    def counts(A):
        w = A[0][:, None] + STEP
        u = sum(
            adjacent(w - A[t][:, None]).astype(np.int32) for t in range(2, min(15, len(A)), 2)
        )
        v = np.zeros_like(u)
        for g in TRIPLE_GUARDS:
            x = w - A[g][:, None]
            # At distance two, axial differences give one common neighbour
            # and mixed differences give two.
            axial = (abs(x) == 2) | (abs(x) == 128) | (abs(x) == 8192)
            v += (distance(x) == 2).astype(np.int32) * (2 - axial.astype(np.int32))
        return w, u, TRIPLE_CLASS[v]

    # The head records even contacts through step 12. At step 16 the
    # single remaining test at step 14 comes from the tail.
    w, u, t = counts(V[:13])
    head = np.where((w == V[1][:, None]) | (u >= 2), 10, 5 * u + t)
    z, b, c = counts(V[::-1])
    tail = np.where(adjacent(z - V[-3][:, None]), 2, (b > 0).astype(np.int32)) * 5 + c
    out = np.empty((len(u), 7), np.uint8)
    out[:, :6] = head + 16 * tail
    # For a 17-chord this is the step-14 test for its forward first leg.
    out[:, 6] = adjacent(V[-1] - V[-4])
    return out


def late_amounts():
    # Only pay a gap-16 pair when it has at most one intervening contact.
    pair = np.zeros((16, 16), np.int32)
    for a in range(10):
        for b in range(15):
            u = a // 5 + (b >= 10)
            if u <= 1:
                raw = PRICE[2][u, TRIPLE_COUNTS[a % 5], 0, u, TRIPLE_COUNTS[b % 5], 0]
                pair[a, b] = min(raw - 2 * CREDIT, ALL_LIMIT - TRIPLE_LIMIT - BUDGET[2][u])
    assert np.all(pair >= 0)
    # A 17-chord with zero shorter pair contacts has a separate
    # contribution for each forward role. Reserve for a possible false 16-pair.
    extra = np.zeros(16, np.int32)
    for a in range(5):
        extra[a] = ALL_LIMIT - BUDGET[3][TRIPLE_COUNTS[a]] - pair[a, :5].max()
        assert extra[a] >= 0
    assert np.all(pair[:5, :5] == pair[:5, :5].T)
    return pair, extra


FAR_PAIR, FAR_CHORD = late_amounts()
MAX_EXTRA = 2 * int(FAR_PAIR.max() + FAR_CHORD.max())
DIVISOR = ceil(F(2 * LOG_UNIT * LOG_UNIT, 2 * LOG_UNIT - MAX_EXTRA))
assert 0 < MAX_EXTRA < DIVISOR


def head_axes(data, x, y, z, j):
    """Choose one contact code per axis for a shortest approach."""
    # Each live component determines a sign of approach to the target.
    # Track its header by axis in the current frame.
    cols = np.column_stack((x > 0, 2 + (y > 0), 4 + (z > 0))).astype(np.int32)
    a, b, c = (np.take_along_axis(data, cols, axis=1) & 15).T
    return rotate_headers(a, b, c, j)


def rotate_headers(a, b, c, j):
    u = np.where(j == 0, a, np.where(j <= 2, b, c))
    v = np.where(j == 0, b, a)
    w = np.where(j <= 2, c, b)
    return u.astype(np.int32) + 16 * v.astype(np.int32) + 256 * w.astype(np.int32)


def transfer():
    """All normalized words by length, with one column per nonreversing move."""
    # Row 0 kills invalid continuations. Row 1 is the one-step walk.
    size = 18103793
    chunk = 1 << 16
    offsets = np.zeros(size, np.int32)
    flags = np.zeros((size, 7), np.uint8)
    suffix = np.zeros(size, np.int32)
    limits = []
    dest = np.zeros((size, 5), np.int32)
    cost = np.zeros_like(dest)
    word = np.array([0], np.uint64)
    parent = np.array([0], np.int32)
    left, right = 1, 2
    recode = recoding_table()
    for length in range(1, CHORD + 1):
        if length == BASE:
            first = left
        if length >= BASE:
            limits.append(left)
        n = length + 1
        words, parents = [], []
        end = right
        for t in range(left, right, chunk):
            stop = min(t + chunk, right)
            sl = slice(t, stop)
            w = word[t - left : stop - left]
            f = parent[t - left : stop - left]  # remove the oldest step
            sites, used = walk(w, length)
            offsets[sl] = sites[-1]
            if length >= BASE:
                flags[sl] = contact_data(sites)
            suffix[sl] = f
            dest[sl] = dest[f]
            cost[sl] = cost[f]
            land = sites[-1][:, None] + STEP[MOVES]
            dest[sl][land == 0] = 0
            active = land != 0
            if length > 1:
                active &= dest[sl] != 0

            # Generate just one representative for steps on unused axes.
            canon = (MOVES[None, :] // 2 < used[:, None]) | (
                MOVES[None, :] == 2 * used[:, None]
            )
            if n > BASE:
                eligible = distance(land) <= CHORD + 2 - n
                if n == 13:
                    # One end of the 7+9 projection may be a move away.
                    eligible |= (distance(land) == 5) & (
                        adjacent(sites[7])[:, None]
                        | (distance(land - sites[7][:, None]) == 2)
                    )
                # Some provisional windows finish on an extension even
                # though we will retain only a shorter suffix.
                if n in (13, 14, 15):
                    a, b = np.nonzero(active & canon & ~eligible)
                    if len(a):
                        V = [x[a] for x in sites] + [land[a, b]]
                        cost[t + a, b] += incremental_cost(n, V)
                active &= eligible
            i, j = np.nonzero(active & canon)
            if len(i) and n <= CHORD:
                V = [x[i] for x in sites] + [land[i, j]]
                cost[t + i, j] += incremental_cost(n, V)
                prev = dest[f[i], j]
                if n == 2:
                    prev[:] = 1
                else:
                    assert np.all((prev >= left) & (prev < right))
                words.append(extend(w[i], j, length, recode))
                parents.append(prev)
                assert end + len(i) <= size
                dest[t + i, j] = np.arange(end, end + len(i), dtype=np.int32)
                end += len(i)

            # These directions still contribute separately to the sum.
            for line in (cost, dest):
                seg = line[sl]
                for a in (1, 2):
                    ix = used == a
                    seg[ix, 2 * a :] = seg[ix, 2 * a - 1, None]
        if n > CHORD:
            break
        word, parent = np.concatenate(words), np.concatenate(parents)
        del words, parents
        left, right = right, end
    assert right == size and first == 1117894
    return first, dest, cost, offsets, limits + [right], suffix, flags


def exp_upper(x):
    # Upper bound on exp(-x) on [-1,2].
    def series(y, n):
        value = F(1)
        for k in range(n, 0, -1):
            value = 1 - y * value / k
        return value

    if x >= 0:
        return series(x, 18)
    den = series(-x, 17)
    assert den > 0
    return 1 / den


def make_weights(cost):
    # Split c into 10000*h+idx, idx in [0,9999]. Round each factor upwards.
    hi = np.array(
        [ceil(SCALE * P * exp_upper(F(h, 1000))) for h in range(-1000, 2001)], dtype=np.int64
    )
    lo = np.array(
        [ceil(SCALE * exp_upper(F(idx, LOG_UNIT))) for idx in range(10000)], dtype=np.int64
    )
    assert min(hi.min(), lo.min()) > 0 and max(hi.max(), lo.max()) <= SCALE
    assert -LOG_UNIT <= cost.min() and cost.max() <= 2 * LOG_UNIT
    for t in range(0, len(cost), 1 << 17):
        b = cost[t : t + (1 << 17)]
        h, idx = np.divmod(b, 10000)
        b[:] = (hi[h + 1000] * lo[idx] + SCALE - 1) // SCALE


# At most one pending target per remaining length.
# Share zero covers all payments due now, including a possible return.
SHARE = (674, 128, 97, 59, 28, 14)
assert sum(SHARE) == 1000 and min(SHARE) > 0


def return_steps():
    # Offsets use the signed base-64 encoding of sites. Index them
    # directly, with padding for negative displacements.
    delta = np.arange(-6 * 4096, 6 * 4096 + 1, dtype=np.int32)
    x = ((delta + 32) & 63) - 32
    y = (((delta + 32 * 65) >> 6) & 63) - 32
    z = (delta + 32 * 65) >> 12
    tables = []
    for s in MOVES:
        u = int(s) // 2
        sg = 1 - 2 * (int(s) % 2)
        a = [x, y, z]
        b = a.pop(u) * sg
        near = (b - 1) + 64 * a[0] + 4096 * a[1]
        tables.append(np.where(b > 0, near, 0))
    # A missing move is marked by -1, since zero is a valid final offset.
    ok = np.stack([x > 0, y > 0, y < 0, z > 0, z < 0], axis=1)
    # Array indices are unshifted displacements via Python negative indexing.
    move = np.full((len(delta), 3), -1, np.int8)
    follow = np.zeros((len(delta), 3), np.int16)
    i, j = np.nonzero(ok & (distance(delta)[:, None] <= 5))
    k = (np.cumsum(ok, axis=1) - 1)[i, j]
    move[delta[i], k] = j
    follow[delta[i], k] = np.stack(tables, axis=1)[i, j]
    return move, follow


def returns(dest, weight, credit, offsets, limits, suffix, flags):
    """Account for 16-pairs, 17-chords and forbidden 18-step returns."""
    move, follow = return_steps()

    def debt(s, x, k, tag):
        # x is the offset to a dropped site, k its distance. Add the
        # immediate amount (if any) outside the cap for future events.
        cap = credit[s] * SHARE[k] // 1000
        if k == 1:
            possible = move[x, 0] >= 0
            j = np.maximum(0, move[x, 0])
            a = tag >> (4 * ((j + 1) // 2)) & 15
            b = flags[s, MOVES[j]] >> 4
            amount = FAR_CHORD[a] * (flags[s, 6] == 0) + FAR_CHORD[b]
            # A return is forbidden on a simple walk. Leave room for
            # simultaneous pair and chord payments at this child.
            z = (credit[dest[s, j]] * SHARE[0] // 1000) * (DIVISOR - MAX_EXTRA) // DIVISOR
            later = np.minimum(cap, weight[s, j] * z // SCALE)
            now = (credit[s] * SHARE[0] // 1000) * amount // DIVISOR
            return np.where(possible, later + now, 0)
        col = move[x, : min(k, 3)]
        i, b = np.nonzero(col >= 0)
        j = col[i, b]
        child = dest[s[i], j]
        if k == 2:
            # Candidate centres are one step from each of the two ends.
            radial = abs(x[i] - STEP[MOVES[j]])
            axis = (radial == 64).astype(np.int32) + 2 * (radial == 4096)
            a = tag[i] >> (axis * 4) & 15
            c = flags[s[i], MOVES[j]] >> 4
            amount = np.zeros(len(s), np.int32)
            np.add.at(amount, i, FAR_PAIR[a, c])
        keep = child != 0
        i, j, b = i[keep], j[keep], b[keep]
        a = tag[i]
        nxt = rotate_headers(a & 15, (a >> 4) & 15, a >> 8, j)
        left = debt(child[keep], follow[x[i], b], k - 1, nxt)
        total = np.zeros(len(s), np.int64)
        np.add.at(total, i, weight[s[i], j] * left // SCALE)
        answer = np.minimum(cap, total)
        if k == 2:
            answer += (credit[s] * SHARE[0] // 1000) * amount // DIVISOR
        return answer

    loss = np.zeros(len(dest), np.int64)
    assert 0 == credit[0] == credit.min() and credit.max() < (1 << 31)
    base, prior = None, None
    for length, (lo, hi) in enumerate(pairwise(limits), BASE):
        k = 17 - length
        issued = np.zeros((hi - lo, 5), np.int32)
        for t in range(lo, hi, 1 << 14):
            end = min(hi, t + (1 << 14))
            gap = -(offsets[t:end, None] + STEP[MOVES])
            i, j = np.nonzero((distance(gap) == k) & (dest[t:end] != 0) & (dest[t:end] < hi))
            x = gap[i, j]
            # Coordinates of this target in the child's frame.
            a = ((x + 32) & 63) - 32
            b = (((x + 32 * 65) >> 6) & 63) - 32
            c = (x + 32 * 65) >> 12
            sign = np.where((j % 2 == 0) & (j != 0), -1, 1)
            d = np.where(j == 0, a, np.where(j <= 2, b, c)) * sign
            y = d + 64 * np.where(j == 0, b, a) + 4096 * np.where(j <= 2, c, b)
            tag = head_axes(flags[t + i], a, b, c, j)
            z = debt(dest[t + i, j], y, k, tag)
            # If the destination is inherited, so are any other targets
            # dropped by this move in the shorter suffix. Multiply the sum
            # by the current row weight only after this addition.
            block = issued[t - lo : end - lo]
            if prior is not None:
                f = suffix[t:end]
                assert np.all((f >= base) & (f < lo))
                block[:] = np.where(dest[t:end] == dest[f], prior[f - base], 0)
            block[i, j] += z.astype(np.int32)
            assert (block >= 0).all() and block.max() < (1 << 30)
            loss[t:end] = (weight[t:end].astype(np.int64) * block // SCALE).sum(1)
        base, prior = lo, issued
    return loss


def lower_bound():
    first, dest, weight, offsets, limits, suffix, flags = transfer()
    print(
        "Active rows",
        len(dest) - first,
        "signed cost range",
        weight.min(),
        weight.max(),
        file=sys.stderr,
    )
    make_weights(weight)
    rows = 1 << 16
    v = np.full(len(dest), 1 << 29, dtype=np.int64)
    v[:first] = 0
    u = v.copy()
    # These steps search for a vector. The last pass is the certificate.
    for step in range(46):
        assert v[first:].min() > 0 and v.max() < 1 << 32
        if step == 17:
            h = 988 * v // 1000
            del u
            loss = returns(dest, weight, h, offsets, limits, suffix, flags)
            del offsets, suffix, flags
            u = v.copy()
        for t in range(first, len(dest), rows):
            sl = slice(t, t + rows)
            ids = dest[sl]
            if step == 0:
                assert np.all((ids == 0) | ((ids >= first) & (ids < len(dest))))
            total = (weight[sl] * v[ids]).sum(axis=1, dtype=np.int64)
            if step < 17:
                u[sl] = 1 + total // SCALE
            else:
                u[sl] = np.maximum(h[sl], 1 + (total - loss[sl] * SCALE) // (SCALE - 3000))
        u, v = v, u

    assert 0 == v[0] < v[first:].min() and v.max() < (1 << 32)
    assert np.all(v >= h) and loss.min() >= 0 and loss.max() < (1 << 32)
    saving = SCALE
    slack = 1 << 62
    for t in range(first, len(dest), rows):
        sl = slice(t, t + rows)
        total = (weight[sl] * v[dest[sl]]).sum(axis=1, dtype=np.int64)
        margin = SCALE * (v[sl] + loss[sl]) - total
        slack = min(slack, int(margin.min()))
        saving = min(saving, int((margin // v[sl]).min()))
    assert slack > 0 and 0 < saving < SCALE
    rho = F(SCALE - saving, SCALE)
    low = F(ceil(LOG_UNIT * P / rho) - 1, LOG_UNIT)
    assert P <= low < 1 and rho * low < P
    print(
        "Minimum slack",
        slack,
        "saving",
        saving,
        "ratio bound",
        rho,
        "vector range",
        v[first:].min(),
        v.max(),
        "decay factor",
        rho * low / P,
        file=sys.stderr,
    )
    return low


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    low = lower_bound()
    high = F("0.3472964")
    # Gomes, Pereira and Sanchis, Theorem 2.1 at d=3.
    assert 0 < high < F(1, 2) and high**3 - 3 * high + 1 < 0
    print(json.dumps({"interval": [str(low), str(high)]}))
