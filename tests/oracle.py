"""Oracles for the grouped search: brute force and the pre-grouping flat search.

``reference_search_lots`` is the original flat meet-in-the-middle search,
kept verbatim as a cross-check: grouping equal-lot-cost stocks must not
change the returned per-stock list, its cost, or the residual objective.
"""

import itertools
from bisect import bisect_right

from app.planner import PlanResult


def brute_force(specs, budget):
    best = None
    for combo in itertools.product(*[range(s.max_lots + 1) for s in specs]):
        cost = sum(s.lot_size * s.price * c for s, c in zip(specs, combo))
        if cost > budget:
            continue
        obj = sum(
            (max(0, s.target - s.held - c * s.lot_size) * s.price) ** 2
            for s, c in zip(specs, combo)
        )
        key = (obj, cost, combo)
        if best is None or key < best:
            best = key
    if best is None:
        return None
    return {"objective": best[0], "cost": best[1], "lots": best[2]}


def reference_search_lots(stocks, budget):
    """The flat per-stock search exactly as it was before grouping."""
    opts = []
    for s in stocks:
        rows = []
        for lots in range(s.max_lots + 1):
            remaining = s.target - s.held - lots * s.lot_size
            gap_value = max(0, remaining) * s.price
            rows.append((lots, lots * s.lot_size * s.price, gap_value * gap_value))
        opts.append(rows)

    n = len(stocks)
    order = sorted(range(n), key=lambda i: (len(opts[i]), i), reverse=True)
    group_a, group_b = [], []
    size_a = size_b = 1
    for i in order:
        if size_a <= size_b:
            group_a.append(i)
            size_a *= len(opts[i])
        else:
            group_b.append(i)
            size_b *= len(opts[i])
    if not group_b:
        group_b.append(group_a.pop())
    group_a.sort()
    group_b.sort()

    weights = [10 ** (n - 1 - i) for i in range(n)]

    def enumerate_group(group):
        out = []
        m = len(group)

        def walk(k, cost, objective, code):
            if k == m:
                out.append((cost, objective, code))
                return
            pos = group[k]
            weight = weights[pos]
            for lots, cost_i, obj_i in opts[pos]:
                walk(k + 1, cost + cost_i, objective + obj_i, code + lots * weight)

        walk(0, 0, 0, 0)
        return out

    right = enumerate_group(group_b)
    right.sort(key=lambda row: (row[0], row[1], row[2]))
    right_costs = [row[0] for row in right]

    pref_obj, pref_cost, pref_code = [], [], []
    best = None
    for cost, obj, code in right:
        if best is None or (obj, cost, code) < best:
            best = (obj, cost, code)
        pref_obj.append(best[0])
        pref_cost.append(best[1])
        pref_code.append(best[2])

    chosen = None
    for cost_l, obj_l, code_l in enumerate_group(group_a):
        limit = budget - cost_l
        if limit < 0:
            continue
        j = bisect_right(right_costs, limit) - 1
        if j < 0:
            continue
        candidate = (
            obj_l + pref_obj[j],
            cost_l + pref_cost[j],
            code_l + pref_code[j],
        )
        if chosen is None or candidate < chosen:
            chosen = candidate

    def objective(lots):
        total = 0
        for spec, count in zip(stocks, lots):
            gap_shares = spec.target - spec.held - count * spec.lot_size
            if gap_shares > 0:
                total += (gap_shares * spec.price) ** 2
        return total

    if chosen is None:
        lots = tuple(0 for _ in stocks)
        return PlanResult(lots, budget, 0, objective(lots), objective(lots))

    _, cost, code = chosen
    lots = tuple((code // weights[i]) % 10 for i in range(n))
    return PlanResult(lots, budget, cost, objective(lots),
                      objective(tuple(0 for _ in stocks)))
