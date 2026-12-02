"""Exactness and edge-case tests for the lot search."""

import random

import pytest

from app.planner import (
    MAX_LOTS_PER_BATCH,
    Reject,
    StockSpec,
    max_lots_for,
    search_lots,
)
from oracle import brute_force, reference_search_lots


def as_specs(rows):
    return [
        StockSpec(code, held, target, lot, price, max_lots_for(held, target, lot))
        for code, held, target, lot, price in rows
    ]


def check_plan(specs, budget, result):
    assert result.cost <= budget
    assert sum(result.lots) > 0 or result.cost == 0
    for spec, lots in zip(specs, result.lots):
        assert 0 <= lots <= spec.max_lots
        assert spec.held + lots * spec.lot_size <= spec.target


def test_matches_brute_force_random():
    rng = random.Random(20261201)
    for _ in range(120):
        n = rng.randint(1, 5)
        rows = []
        for i in range(n):
            lot = rng.choice([1, 10, 100])
            price = rng.randint(1, 4000)
            held = rng.randint(0, 20) * lot
            target = held + rng.randint(0, 10) * lot
            rows.append((f"S{i}", held, target, lot, price))
        specs = as_specs(rows)
        budget = rng.choice([0, rng.randint(0, 200_000), rng.randint(0, 5_000_000)])
        result = search_lots(specs, budget)
        expected = brute_force(specs, budget)
        check_plan(specs, budget, result)
        if expected is None:
            assert result.cost == 0
            continue
        assert result.residual_value == expected["objective"]
        assert result.cost == expected["cost"]
        assert tuple(result.lots) == expected["lots"]


def test_never_buys_past_target_and_caps_at_eight_lots():
    specs = as_specs([
        ("A", 900, 1000, 100, 1000),   # one lot missing
        ("B", 0, 2000, 100, 1000),     # 20 lots missing, batch cap 8
        ("C", 500, 500, 100, 1000),    # done
    ])
    result = search_lots(specs, 10**9)
    assert result.lots == (1, 8, 0)
    assert result.residual_value == (2000 - 800) ** 2 * 1000**2
    assert result.cost == 900 * 1000


def test_budget_too_small_returns_empty_list():
    specs = as_specs([("A", 0, 100, 100, 1000)])
    result = search_lots(specs, 99_999)
    assert result.lots == (0,)
    assert result.cost == 0
    assert result.residual_value == 100_000**2


def test_square_objective_concentrates_on_the_deepest_gap():
    # Both gaps are in whole lots.  The squared objective values each extra
    # share at the *remaining* gap, so with a tight budget it is correct to
    # keep feeding the still-deep stock B rather than finish small A first.
    specs = as_specs([
        ("A", 0, 400, 100, 1000),
        ("B", 0, 1000, 100, 1000),
    ])
    result = search_lots(specs, 700_000)
    # (1, 6) and (0, 7) tie on objective and cost; the tie-break picks the
    # lexicographically smaller lot vector.
    assert result.lots == (0, 7)
    assert result.cost == 700_000
    assert result.residual_value == 400_000**2 + 300_000**2


def test_zero_budget_and_no_stocks():
    assert search_lots([], 0).lots == ()
    assert search_lots([], 123).cost == 0
    specs = as_specs([("A", 0, 100, 100, 1000)])
    result = search_lots(specs, 0)
    assert result.lots == (0,)


def test_rejects_negative_budget():
    with pytest.raises(Reject):
        search_lots(as_specs([("A", 0, 100, 100, 1000)]), -1)


def test_tie_break_is_lexicographic_in_input_order():
    specs = as_specs([("A", 0, 100, 100, 1000), ("B", 0, 100, 100, 1000)])
    two = search_lots(specs, 100_000)
    assert two.lots == (0, 1)
    assert two.residual_value == 100_000**2
    reversed_specs = list(reversed(specs))
    flipped = search_lots(reversed_specs, 100_000)
    # The rule is positional: the first positive lot goes as late as possible,
    # so with the basket listed B, A the solver buys A.
    assert flipped.lots == (0, 1)


def test_rejects_more_than_eight_lots_in_spec():
    with pytest.raises(Reject):
        search_lots([StockSpec("A", 0, 2000, 100, 1000, 9)], 10**9)


def test_twelve_stock_worst_case_is_fast():
    import time

    specs = [
        StockSpec(f"S{i:02d}", 0, 1000, 100, 20_000 + i * 137, MAX_LOTS_PER_BATCH)
        for i in range(12)
    ]
    started = time.time()
    result = search_lots(specs, 10**12)
    assert time.time() - started < 30
    assert result.lots == (8,) * 12


def random_shared_value_specs(rng, n):
    """Random specs whose per-lot costs come from a small pool, so the
    equal-cost grouping actually kicks in (with mixed lot sizes)."""
    pool = [7_000, 10_000, 23_500]
    rows = []
    for i in range(n):
        value = rng.choice(pool)
        divisors = [d for d in (1, 5, 10, 25, 50, 100, 200) if value % d == 0]
        lot = rng.choice(divisors)
        price = value // lot
        held = rng.randint(0, 2000)
        target = held + rng.randint(0, 1200)
        rows.append((f"S{i}", held, target, lot, price))
    return as_specs(rows)


def assert_same_plan(specs, budget):
    grouped = search_lots(specs, budget)
    flat = reference_search_lots(specs, budget)
    assert grouped.lots == flat.lots
    assert grouped.cost == flat.cost
    assert grouped.residual_value == flat.residual_value
    assert grouped.gap_before == flat.gap_before
    return grouped


def test_grouped_search_matches_flat_reference_random():
    rng = random.Random(20261202)
    for _ in range(60):
        specs = random_shared_value_specs(rng, rng.randint(1, 8))
        budget = rng.choice([0, rng.randint(0, 100_000), rng.randint(0, 8_000_000)])
        assert_same_plan(specs, budget)


def test_grouped_search_matches_flat_reference_twelve_stocks():
    rng = random.Random(20261203)
    for _ in range(3):
        specs = random_shared_value_specs(rng, 12)
        budget = rng.randint(0, 8_000_000)
        assert_same_plan(specs, budget)


def test_grouped_search_matches_brute_force_random():
    rng = random.Random(20261204)
    for _ in range(40):
        specs = random_shared_value_specs(rng, rng.randint(1, 5))
        budget = rng.choice([0, rng.randint(0, 200_000), rng.randint(0, 3_000_000)])
        result = search_lots(specs, budget)
        expected = brute_force(specs, budget)
        check_plan(specs, budget, result)
        assert expected is not None
        assert result.residual_value == expected["objective"]
        assert result.cost == expected["cost"]
        assert tuple(result.lots) == expected["lots"]


def test_group_stats_report_candidates_per_group():
    specs = [
        StockSpec("A", 0, 800, 100, 235, 8),   # 235.00 元/手 ┐ 同额组
        StockSpec("B", 0, 400, 50, 470, 8),    # 235.00 元/手 ┘ 每手股数不同
        StockSpec("C", 0, 300, 100, 100, 3),   # 100.00 元/手，自成一组
    ]
    result = search_lots(specs, 10**9)
    assert [(g.codes, g.lot_value, g.candidates) for g in result.groups] == [
        (("A", "B"), 23_500, 17),   # 合计 0..16 手，每个总手数一个候选
        (("C",), 10_000, 4),        # 0..3 手
    ]
    # 预算只够每组更少的总手数时，候选数随之缩减。
    result = search_lots(specs, 25_000)
    assert [(g.codes, g.candidates) for g in result.groups] == [
        (("A", "B"), 2),            # 预算只够 0..1 手（2×23500 > 25000）
        (("C",), 3),                # 0..2 手
    ]


def test_group_tie_break_keeps_flat_lexicographic_rule():
    # 三只每手金额相同的股票：2 手的各种分法同分，取手数向量字典序最小。
    specs = as_specs([("A", 0, 100, 100, 100),
                      ("B", 0, 100, 100, 100),
                      ("C", 0, 100, 100, 100)])
    result = search_lots(specs, 20_000)
    assert result.lots == (0, 1, 1)
    assert result.cost == 20_000
    assert result.residual_value == 10_000**2
    assert len(result.groups) == 1
    assert result.groups[0].candidates == 3   # 合计 0、1、2 手


def test_same_lot_value_with_different_lot_sizes_groups_together():
    specs = as_specs([
        ("A", 0, 200, 100, 235),   # 235.00 元/手，缺口 470.00 元
        ("B", 0, 50, 50, 470),     # 235.00 元/手，缺口 235.00 元
    ])
    result = search_lots(specs, 23_500)
    # 一手花 235.00 元；A 的缺口更深，这一手给 A。
    assert result.lots == (1, 0)
    assert result.cost == 23_500
    assert result.residual_value == 2 * 23_500**2
    assert [(g.codes, g.lot_value, g.candidates) for g in result.groups] == [
        (("A", "B"), 23_500, 2),
    ]


def test_grouping_does_not_change_seeded_style_basket():
    # 与内置样例同结构（两个同额组 + 若干单股组），对拍平铺搜索。
    specs = as_specs([
        ("510300", 2000, 3000, 100, 235),
        ("510500", 1000, 1800, 100, 235),
        ("159915", 500, 1200, 50, 470),
        ("512880", 0, 600, 100, 308),
        ("515180", 300, 800, 100, 1275),
        ("512690", 200, 600, 100, 684),
        ("516160", 100, 400, 200, 342),
        ("159949", 1000, 1200, 100, 2730),
        ("512480", 900, 1000, 100, 990),
        ("513100", 0, 1200, 100, 10850),
        ("511010", 500, 500, 100, 15200),
        ("512170", 100, 1000, 100, 3380),
    ])
    result = assert_same_plan(specs, 12_000_000)
    assert [g.candidates for g in result.groups] == [25, 7, 6, 6, 3, 2, 9, 1, 9]
    assert sum(g.candidates for g in result.groups) < 9 ** 12
