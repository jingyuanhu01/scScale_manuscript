"""Budget-exact planning. Fixed additive DP; exact small state DP; stateful large-plan search."""

import numpy as np
from numba import njit


def knapsack(costs, values, budget):
    costs = np.asarray(costs, int)
    values = np.asarray(values, float)
    v = np.full(budget + 1, -np.inf)
    v[0] = 0.0
    take = np.zeros((len(costs), budget + 1), bool)
    for i, (c, s) in enumerate(zip(costs, values)):
        prev = v.copy()
        candidate = prev[:-c] + s
        improve = candidate > prev[c:]
        v[c:] = np.where(improve, candidate, prev[c:])
        take[i, c:] = improve
    plans = {}
    for b in range(budget + 1):
        if not np.isfinite(v[b]):
            continue
        left = b
        p = []
        for i in range(len(costs) - 1, -1, -1):
            if take[i, left]:
                p.append(i)
                left -= costs[i]
        assert left == 0
        plans[b] = list(reversed(p))
    return v, plans


@njit(cache=True)
def score_sequence(
    plan, ids, amounts, lengths, costs, initial, capacity, line, drug, C, s, tc, td
):
    counts = initial.copy()
    remaining = capacity.copy()
    lc = np.zeros(44)
    dc = np.zeros(94)
    used = np.zeros(len(costs), np.uint8)
    total = 0.0
    cost = 0
    for j in range(len(counts)):
        lc[line[j]] += counts[j]
        dc[drug[j]] += counts[j]
    for action in plan:
        if action < 0 or action >= len(costs) or used[action]:
            return -np.inf
        used[action] = 1
        cost += costs[action]
        # Simultaneous-bundle score: all members see the same pre-batch coverage counts.
        gain = 0.0
        for k in range(lengths[action]):
            j = ids[action, k]
            b = amounts[action, k]
            if b > remaining[j]:
                return -np.inf
            gain += (
                C[j]
                * np.exp(-tc * lc[line[j]] / 1000 - td * dc[drug[j]] / 1000)
                * np.log1p(b / ((counts[j] + s) * (counts[j] + s + b + 1)))
            )
        total += gain
        for k in range(lengths[action]):
            j = ids[action, k]
            b = amounts[action, k]
            counts[j] += b
            remaining[j] -= b
            lc[line[j]] += b
            dc[drug[j]] += b
    return total


@njit(cache=True)
def marginal_values(ids, amounts, lengths, counts, remaining, line, drug, C, s, tc, td):
    lc = np.zeros(44)
    dc = np.zeros(94)
    for j in range(len(counts)):
        lc[line[j]] += counts[j]
        dc[drug[j]] += counts[j]
    values = np.zeros(len(lengths))
    for a in range(len(lengths)):
        for k in range(lengths[a]):
            j = ids[a, k]
            b = amounts[a, k]
            if b > remaining[j]:
                values[a] = -np.inf
                break
            values[a] += (
                C[j]
                * np.exp(-tc * lc[line[j]] / 1000 - td * dc[drug[j]] / 1000)
                * np.log1p(b / ((counts[j] + s) * (counts[j] + s + b + 1)))
            )
    return values


class Problem:
    def __init__(self, bundle, costs, initial, capacity, line, drug, C, s, tc, td):
        self.bundle = np.asarray(bundle, np.int64)
        self.costs = np.asarray(costs, np.int64)
        self.initial = np.asarray(initial, np.int64)
        self.capacity = np.asarray(capacity, np.int64)
        self.line = np.asarray(line, np.int64)
        self.drug = np.asarray(drug, np.int64)
        self.C = np.asarray(C, float)
        self.s = float(s)
        self.tc = float(tc)
        self.td = float(td)
        self.lengths = np.count_nonzero(bundle, axis=1).astype(np.int64)
        width = int(max(self.lengths))
        self.ids = np.zeros((len(bundle), width), np.int64)
        self.amounts = np.zeros_like(self.ids)
        for a, row in enumerate(self.bundle):
            js = np.flatnonzero(row)
            self.ids[a, : len(js)] = js
            self.amounts[a, : len(js)] = row[js]
        self.args = (
            self.ids,
            self.amounts,
            self.lengths,
            self.costs,
            self.initial,
            self.capacity,
            self.line,
            self.drug,
            self.C,
            self.s,
            self.tc,
            self.td,
        )

    def score(self, plan):
        return float(score_sequence(np.asarray(plan, np.int64), *self.args))

    def marginals(self, counts=None, capacity=None):
        return marginal_values(
            self.ids,
            self.amounts,
            self.lengths,
            self.initial if counts is None else counts,
            self.capacity if capacity is None else capacity,
            self.line,
            self.drug,
            self.C,
            self.s,
            self.tc,
            self.td,
        )

    def greedy(self, budget, power=1, seed=0):
        rng = np.random.default_rng(seed)
        n = self.initial.copy()
        left = self.capacity.copy()
        chosen = []
        remaining = budget
        while remaining:
            values = self.marginals(n, left) / (self.costs**power)
            values[self.costs > remaining] = -np.inf
            values[chosen] = -np.inf
            best = values.max()
            assert np.isfinite(best), "No budget completion"
            ties = np.flatnonzero(np.isclose(values, best, rtol=1e-12, atol=0))
            a = int(rng.choice(ties))
            chosen.append(a)
            n += self.bundle[a]
            left -= self.bundle[a]
            remaining -= int(self.costs[a])
        return chosen

    def improve(self, initial_plan, budget, seed, iterations=30000, callback=None):
        rng = np.random.default_rng(seed)
        plan = list(initial_plan)
        best = self.score(plan)
        assert np.isfinite(best) and self.costs[plan].sum() == budget
        bins = {int(c): np.flatnonzero(self.costs == c) for c in np.unique(self.costs)}
        accepted = 0
        for it in range(iterations):
            p = plan.copy()
            kind = it % 5
            L = len(p)
            if kind == 0:
                k = int(rng.integers(L))
                p[k] = int(rng.choice(bins[int(self.costs[p[k]])]))
            elif kind == 1:
                i, j = rng.choice(L, 2, replace=False)
                p[i], p[j] = p[j], p[i]
            elif kind == 2:
                k = int(rng.integers(L))
                cost = int(self.costs[p[k]])
                splits = [c for c in bins if cost - c in bins]
                if not splits:
                    continue
                c = int(rng.choice(splits))
                p[k : k + 1] = [
                    int(rng.choice(bins[c])),
                    int(rng.choice(bins[cost - c])),
                ]
            elif kind == 3:
                i, j = sorted(rng.choice(L, 2, replace=False))
                cost = int(self.costs[p[i]] + self.costs[p[j]])
                if cost not in bins:
                    continue
                p[i] = int(rng.choice(bins[cost]))
                p.pop(j)
            else:
                i, j = sorted(rng.choice(L, 2, replace=False))
                cost = int(self.costs[p[i]] + self.costs[p[j]])
                splits = [c for c in bins if cost - c in bins]
                c = int(rng.choice(splits))
                p[i] = int(rng.choice(bins[c]))
                p[j] = int(rng.choice(bins[cost - c]))
            v = self.score(p)
            if v > best + 1e-14:
                plan = p
                best = v
                accepted += 1
            if callback is not None and (it + 1) % 1000 == 0:
                callback(it + 1, best, accepted)
        assert self.costs[plan].sum() == budget and len(set(plan)) == len(plan)
        return plan, best, accepted
