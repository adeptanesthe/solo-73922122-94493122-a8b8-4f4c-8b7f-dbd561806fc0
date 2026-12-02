"""Core arithmetic and the combination search for the end-of-day top-up drill.

Money is always an integer number of cents; share counts are integers.
The search is exact (meet in the middle): for every candidate list of lots
it minimises ``sum(max(0, target - projected - lots*lot_size)^2 * price^2)``
over the stocks, subject to an integer-cent cash budget.

Stocks whose lot costs the same money (``price * lot_size``) are merged into
one group: the basket-wide search then compares a single candidate per
affordable group total instead of every per-stock split, which shrinks the
search without changing the result.  Inside a group the best split of each
total is found by a small dynamic program; ties keep the lexicographically
smallest lot vector in basket order, exactly as the flat search did, so the
returned per-stock list is identical to enumerating every split.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

MAX_LOTS_PER_BATCH = 8


class Reject(Exception):
    """A request that must be refused; the message is shown to the trader."""


@dataclass(frozen=True)
class StockSpec:
    code: str
    held: int          # shares projected before this batch (book + pending)
    target: int        # goal after this settlement
    lot_size: int      # shares per lot
    price: int         # fixed price in cents per share
    max_lots: int      # lots this batch may still buy (<= 8, never past target)


@dataclass(frozen=True)
class GroupStat:
    """One equal-lot-cost group as seen by the basket-wide search."""

    codes: tuple         # member stock codes in basket order
    lot_value: int       # cents one lot of any member costs (price * lot_size)
    candidates: int      # affordable totals offered to the basket search


@dataclass(frozen=True)
class PlanResult:
    lots: tuple[int, ...]        # one entry per stock, same order as input
    budget: int                  # cents available for the plan
    cost: int                    # cents the plan will spend
    residual_value: int          # squared money gap left after the plan
    gap_before: int              # squared money gap before the plan
    groups: tuple = ()           # GroupStat entries, in first-appearance order


def validate_stock(code, held, target, lot_size, price):
    code = str(code).strip()
    if not code:
        raise Reject("股票代码不能为空")
    if len(code) > 20:
        raise Reject(f"{code}: 股票代码过长")
    for name, value in (("持股数", held), ("目标股数", target)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise Reject(f"{code}: {name}必须是整数")
        if value < 0:
            raise Reject(f"{code}: {name}不能为负")
    if not isinstance(lot_size, int) or isinstance(lot_size, bool) or lot_size <= 0:
        raise Reject(f"{code}: 每手股数必须是正整数")
    if not isinstance(price, int) or isinstance(price, bool) or price <= 0:
        raise Reject(f"{code}: 固定股价必须为正整数分")
    if target < held:
        raise Reject(f"{code}: 目标股数不能低于当前持股数")
    return StockSpec(code, held, target, lot_size, price, 0)


def max_lots_for(held, target, lot_size):
    """Whole lots this batch may buy: missing lots capped at 8, at least 0."""
    missing = max(0, target - held)
    return min(MAX_LOTS_PER_BATCH, missing // lot_size)


def _objective(stocks, lots):
    total = 0
    for spec, count in zip(stocks, lots):
        gap_shares = spec.target - spec.held - count * spec.lot_size
        if gap_shares > 0:
            total += (gap_shares * spec.price) ** 2
    return total


def _cost(stocks, lots):
    return sum(spec.lot_size * spec.price * count for spec, count in zip(stocks, lots))


def _group_options(stocks, indices, budget, weights):
    """One candidate per affordable total lot count for a same-cost group.

    Every member lot costs the same ``c`` cents, so a total of ``t`` lots
    always costs ``t * c`` and only the split matters.  A suffix dynamic
    program gives, for each total, the smallest squared money gap; the split
    is then reconstructed as the lexicographically smallest lot vector (in
    basket order) reaching it, which is all the global tie-break needs.
    Totals costing more than ``budget`` are never buyable and are skipped.
    """
    c = stocks[indices[0]].lot_size * stocks[indices[0]].price
    gaps = [(stocks[i].target - stocks[i].held) * stocks[i].price for i in indices]
    caps = [stocks[i].max_lots for i in indices]
    k = len(indices)
    total = sum(caps)

    # suf[p][t]: smallest squared-gap sum using stocks p..k-1 with exactly
    # t lots; None when t exceeds their combined caps.  Within the caps a
    # residual gap stays non-negative, so the money gap after v lots is
    # exactly ``gap - c * v``.
    suf = [[None] * (total + 1) for _ in range(k + 1)]
    suf[k][0] = 0
    for p in range(k - 1, -1, -1):
        gap = gaps[p]
        for t in range(total + 1):
            best = None
            for v in range(min(caps[p], t) + 1):
                rest = suf[p + 1][t - v]
                if rest is None:
                    continue
                value = (gap - c * v) ** 2 + rest
                if best is None or value < best:
                    best = value
            suf[p][t] = best

    options = []
    for t in range(min(total, budget // c) + 1):
        obj = suf[0][t]
        # Reconstruct the lexicographically smallest split: each stock in
        # turn takes the fewest lots that still allows an optimal rest.
        code = 0
        remaining = t
        for p in range(k):
            gap = gaps[p]
            for v in range(min(caps[p], remaining) + 1):
                rest = suf[p + 1][remaining - v]
                if rest is not None and (gap - c * v) ** 2 + rest == obj:
                    code += v * weights[indices[p]]
                    obj = rest
                    remaining -= v
                    break
        options.append((t * c, suf[0][t], code))
    return options


def search_lots(stocks, budget):
    """Find the lot list minimising the squared money gap within ``budget``.

    ``max_lots`` must already respect the 8-lot ceiling and the target.
    Ties prefer the cheaper list, then the lexicographically smaller lot
    vector in the input stock order; the result is therefore deterministic.
    Stocks with the same per-lot cost are searched as one group (one
    candidate per group total); the per-stock answer is unchanged.
    """
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise Reject("预算必须是非负整数分")
    if not stocks:
        return PlanResult((), budget, 0, 0, 0)
    for s in stocks:
        if s.max_lots < 0 or s.max_lots > MAX_LOTS_PER_BATCH:
            raise Reject(f"{s.code}: 每批手数上限必须在 0 到 8 之间")
        if s.held + s.max_lots * s.lot_size > s.target:
            raise Reject(f"{s.code}: 手数上限会超过目标股数")

    n = len(stocks)
    # Lot values are 0..8, so one decimal digit per stock.  Each stock keeps
    # the digit position of its original index, which makes the numeric code
    # order equal to lexicographic order of the lot vector by stock order.
    weights = [10 ** (n - 1 - i) for i in range(n)]

    # Merge stocks whose lot costs the same money (price * lot_size) into
    # groups, in first-appearance order so the report is deterministic.
    by_value = {}
    for i, s in enumerate(stocks):
        by_value.setdefault(s.lot_size * s.price, []).append(i)

    opts = []
    stats = []
    for indices in by_value.values():
        options = _group_options(stocks, indices, budget, weights)
        opts.append(options)
        stats.append(GroupStat(
            tuple(stocks[i].code for i in indices),
            stocks[indices[0]].lot_size * stocks[indices[0]].price,
            len(options),
        ))

    g = len(opts)
    order = sorted(range(g), key=lambda i: (len(opts[i]), i), reverse=True)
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

    def enumerate_group(group):
        out = []
        m = len(group)

        def walk(k, cost, objective, code):
            if k == m:
                out.append((cost, objective, code))
                return
            for cost_i, obj_i, code_i in opts[group[k]]:
                walk(k + 1, cost + cost_i, objective + obj_i, code + code_i)

        walk(0, 0, 0, 0)
        return out

    right = enumerate_group(group_b)
    right.sort(key=lambda row: (row[0], row[1], row[2]))
    right_costs = [row[0] for row in right]

    # For each cost-sorted prefix of the right group, keep the row with the
    # smallest objective (ties: cheaper cost, then smaller lot code).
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

    if chosen is None:
        lots = tuple(0 for _ in stocks)
        return PlanResult(lots, budget, 0, _objective(stocks, lots),
                          _objective(stocks, lots), tuple(stats))

    _, cost, code = chosen
    lots = tuple((code // weights[i]) % 10 for i in range(n))
    assert cost == _cost(stocks, lots), "搜索成本与清单不一致"
    return PlanResult(lots, budget, cost, _objective(stocks, lots),
                      _objective(stocks, tuple(0 for _ in stocks)),
                      tuple(stats))


def build_plan(stocks, cash, locked):
    """Plan for the whole basket using ``cash - locked`` as the budget."""
    budget = cash - locked
    if budget < 0:
        raise Reject("账上现金低于余单锁款，预算为负")
    return search_lots(stocks, budget)
