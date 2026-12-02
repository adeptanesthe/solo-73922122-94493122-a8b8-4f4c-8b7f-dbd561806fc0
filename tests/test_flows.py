"""End-to-end flows through the Flask app and SQLite book."""

import json
import re

import pytest

from app import create_app
from app.planner import StockSpec, max_lots_for


@pytest.fixture()
def client(tmp_path):
    app = create_app(str(tmp_path / "desk.sqlite3"))
    app.config.update(TESTING=True)
    return app.test_client()


def state(client):
    return client.get("/api/state").get_json()


def trial_token(resp):
    assert resp.status_code == 200
    match = re.search(rb'name="token" value="([^"]+)"', resp.data)
    assert match, "trial page must offer a confirm button"
    return match.group(1).decode()


def expected_plan(before, budget):
    specs = []
    for row in before["stocks"]:
        held = row["projected"]
        specs.append(StockSpec(
            row["code"], held, row["target"], row["lot_size"], row["price_cents"],
            max_lots_for(held, row["target"], row["lot_size"]),
        ))
    from oracle import reference_search_lots
    plan = reference_search_lots(specs, budget)
    return {s.code: lots for s, lots in zip(specs, plan.lots) if lots}, plan


def test_seed_state(client):
    s = state(client)
    assert s["cash"] == 12_000_000
    assert s["locked"] == 0
    assert s["available"] == 12_000_000
    assert len(s["stocks"]) == 12
    assert s["orders"] == []


def test_seed_contains_equal_lot_value_groups(client):
    s = state(client)
    by_value = {}
    for r in s["stocks"]:
        by_value.setdefault(r["lot_size"] * r["price_cents"], []).append(r["code"])
    groups = {tuple(codes) for codes in by_value.values() if len(codes) > 1}
    # 每手 235.00 元：两只 100 股/手 @ 2.35 元，一只 50 股/手 @ 4.70 元
    assert ("510300", "510500", "159915") in groups
    # 每手 684.00 元：100 股/手 @ 6.84 元 与 200 股/手 @ 3.42 元
    assert ("512690", "516160") in groups


def group_rows(page):
    """Parse the per-group candidate table from a trial page."""
    rows = re.findall(
        r'<td class="num">([\d.]+) 元</td>\s*<td>(.*?)</td>\s*'
        r'<td class="num">(\d+)</td>',
        page, re.S,
    )
    out = {}
    for lot_value, codes_html, candidates in rows:
        codes = tuple(re.findall(r"<code>(\w+)</code>", codes_html))
        out[codes] = (lot_value, int(candidates))
    return out


def test_trial_page_shows_group_candidate_counts(client):
    resp = client.post("/trial")
    assert resp.status_code == 200
    page = resp.data.decode()
    assert "参加全篮子比较的候选数" in page
    rows = group_rows(page)
    # 同额组按合计手数出候选：8+8+8=24 手 → 25 个候选；4+1=5 手 → 6 个候选。
    assert rows[("510300", "510500", "159915")] == ("235.00", 25)
    assert rows[("512690", "516160")] == ("684.00", 6)
    # 单股组照常每股 0..上限 手。
    assert rows[("513100",)] == ("10850.00", 9)
    assert rows[("511010",)] == ("15200.00", 1)
    assert len(rows) == 9


def test_trial_does_not_lock_and_matches_exact_optimum(client):
    before = state(client)
    resp = client.post("/trial")
    token = trial_token(resp)
    after = state(client)
    assert after["cash"] == before["cash"]
    assert after["locked"] == 0
    assert after["orders"] == []

    expected_lots, plan = expected_plan(before, before["available"])
    page = resp.data.decode()
    for code, lots in expected_lots.items():
        assert f"<code>{code}</code>" in page
    assert expected_lots, "demo basket should have something to buy"
    assert str(plan.cost // 100) in page.replace(",", "")
    assert token


def test_issue_locks_cash_and_creates_orders(client):
    before = state(client)
    token = trial_token(client.post("/trial"))
    expected_lots, plan = expected_plan(before, before["available"])

    resp = client.post("/issue", data={"token": token})
    assert resp.status_code == 302
    after = state(client)
    assert after["cash"] == before["cash"]
    assert after["locked"] == plan.cost
    assert after["available"] == before["cash"] - plan.cost
    assert {o["code"]: o["lots_total"] for o in after["orders"]} == expected_lots
    assert all(o["status"] == "ACTIVE" for o in after["orders"])


def test_fill_cannot_exceed_target(client):
    _custom_book(client)
    token = trial_token(client.post("/trial"))
    client.post("/issue", data={"token": token})
    s = state(client)
    order = s["orders"][0]
    resp = client.post("/fill", data={"order_id": order["id"],
                                      "lots": order["lots_total"] + 1})
    assert resp.status_code == 400
    after = state(client)
    assert after["cash"] == s["cash"]
    assert after["locked"] == s["locked"]


def test_cancel_partial_remainder_keeps_order_active(client):
    token = trial_token(client.post("/trial"))
    client.post("/issue", data={"token": token})
    s = state(client)
    order = next(o for o in s["orders"] if o["lots_remaining"] > 1)
    client.post("/cancel", data={"order_id": order["id"], "lots": 1})
    after = state(client)
    row = next(o for o in after["orders"] if o["id"] == order["id"])
    assert row["status"] == "ACTIVE"
    assert row["lots_remaining"] == order["lots_remaining"] - 1


def test_fill_deducts_cash_and_increases_holding(client):
    before = state(client)
    token = trial_token(client.post("/trial"))
    client.post("/issue", data={"token": token})
    s = state(client)
    order = s["orders"][0]
    stock = next(r for r in s["stocks"] if r["code"] == order["code"])
    amount = order["lot_size"] * order["price_cents"]

    resp = client.post("/fill", data={"order_id": order["id"], "lots": 1})
    assert resp.status_code == 302
    after = state(client)
    assert after["cash"] == s["cash"] - amount
    assert after["locked"] == s["locked"] - amount
    stock_after = next(r for r in after["stocks"] if r["code"] == order["code"])
    assert stock_after["held"] == stock["held"] + order["lot_size"]
    order_after = next(o for o in after["orders"] if o["id"] == order["id"])
    assert order_after["lots_remaining"] == order["lots_remaining"] - 1


def test_cancel_remainder_releases_locked_cash(client):
    token = trial_token(client.post("/trial"))
    client.post("/issue", data={"token": token})
    s = state(client)
    order = s["orders"][0]
    value = order["lots_remaining"] * order["lot_size"] * order["price_cents"]

    resp = client.post("/cancel", data={"order_id": order["id"]})
    assert resp.status_code == 302
    after = state(client)
    assert after["cash"] == s["cash"]
    assert after["locked"] == s["locked"] - value
    assert after["available"] == s["available"] + value
    order_after = next(o for o in after["orders"] if o["id"] == order["id"])
    assert order_after["status"] == "CANCELLED"
    assert order_after["lots_remaining"] == 0


def _custom_book(client, cash="2500.00"):
    resp = client.post("/setup", data={
        "cash": cash,
        "code": ["AAA", "BBB", "CCC"],
        "held": ["0", "0", "0"],
        "target": ["2000", "2000", "2000"],
        "lot_size": ["100", "100", "100"],
        "price": ["1.00", "1.00", "1.00"],
    })
    assert resp.status_code == 302


def test_stale_list_is_rejected_when_cash_changed(client):
    _custom_book(client)
    token1 = trial_token(client.post("/trial"))
    assert client.post("/issue", data={"token": token1}).status_code == 302
    s = state(client)
    token2 = trial_token(client.post("/trial"))
    before = state(client)
    # Release one pending lot: available cash rises, so it no longer equals
    # the snapshot taken when list 2 was built.
    order = s["orders"][0]
    client.post("/cancel", data={"order_id": order["id"], "lots": 1})
    resp = client.post("/issue", data={"token": token2})
    assert resp.status_code == 409
    assert "可用现金" in resp.data.decode()
    after = state(client)
    assert after["cash"] == before["cash"]
    assert len(after["orders"]) == len(before["orders"])
    assert any("可用现金" in (t["decision_note"] or "")
               for t in after["trials"] if t["status"] == "REJECTED")


def test_stale_list_is_rejected_when_projected_holdings_changed(client):
    """Tamper the stored projection: the cash snapshot is unchanged."""
    token = trial_token(client.post("/trial"))
    before = state(client)
    from app import db as dbmod

    conn = dbmod.connect(client.application.config["DB_PATH"])
    try:
        row = conn.execute("SELECT projected_json FROM trials WHERE token = ?",
                           (token,)).fetchone()
        projected = json.loads(row["projected_json"])
        projected[sorted(projected)[0]] += 100
        with dbmod.transaction(conn):
            conn.execute("UPDATE trials SET projected_json = ? WHERE token = ?",
                         (dbmod.snapshot_json(projected), token))
    finally:
        conn.close()
    resp = client.post("/issue", data={"token": token})
    assert resp.status_code == 409
    assert "预计持股" in resp.data.decode()
    after = state(client)
    assert after["locked"] == before["locked"]
    assert after["cash"] == before["cash"]
    assert len(after["orders"]) == len(before["orders"])


def test_issue_unaffected_list_succeeds_and_only_once(client):
    token = trial_token(client.post("/trial"))
    resp = client.post("/issue", data={"token": token})
    assert resp.status_code == 302
    once = state(client)
    again = client.post("/issue", data={"token": token})
    assert again.status_code == 409
    twice = state(client)
    assert twice["locked"] == once["locked"]
    assert twice["cash"] == once["cash"]
    assert len(twice["orders"]) == len(once["orders"])


def test_same_list_from_new_trial_is_not_issued_twice(client):
    token1 = trial_token(client.post("/trial"))
    client.post("/issue", data={"token": token1})
    s = state(client)
    # Cancel every remainder: cash and holdings return to the starting point,
    # so a new trial sees the same inputs and produces the same list.
    for order in s["orders"]:
        client.post("/cancel", data={"order_id": order["id"]})
    back = state(client)
    assert back["available"] == 12_000_000
    token2 = trial_token(client.post("/trial"))
    resp = client.post("/issue", data={"token": token2})
    assert resp.status_code == 409
    after = state(client)
    assert after["locked"] == 0
    assert after["available"] == 12_000_000


def stored_lots(client, token):
    from app import db as dbmod

    conn = dbmod.connect(client.application.config["DB_PATH"])
    try:
        row = conn.execute("SELECT lots_json FROM trials WHERE token = ?",
                           (token,)).fetchone()
        return json.loads(row["lots_json"])
    finally:
        conn.close()


def test_retrial_after_full_cancel_gives_same_list_and_still_dedupes(client):
    """撤单把可用现金和预计持股恢复原值后，再试算必须给出同一份逐股清单，
    而这份清单确认时仍按「同一清单最多发一次」拒绝。"""
    token1 = trial_token(client.post("/trial"))
    lots1 = stored_lots(client, token1)
    assert lots1, "内置样例应当给出非空清单"
    assert client.post("/issue", data={"token": token1}).status_code == 302
    s = state(client)
    assert s["locked"] > 0

    # 撤掉全部余单：可用现金与预计持股都回到试算前的值。
    for order in s["orders"]:
        client.post("/cancel", data={"order_id": order["id"]})
    back = state(client)
    assert back["available"] == 12_000_000
    assert back["locked"] == 0
    assert all(r["pending_lots"] == 0 for r in back["stocks"])

    token2 = trial_token(client.post("/trial"))
    assert stored_lots(client, token2) == lots1, "同样的账面必须给出同一份逐股清单"

    resp = client.post("/issue", data={"token": token2})
    assert resp.status_code == 409
    assert "最多发一次" in resp.data.decode()
    after = state(client)
    assert after["locked"] == 0
    assert after["available"] == 12_000_000
    assert after["orders"] == back["orders"]


def test_accounting_identity_holds_after_mixed_actions(client):
    token = trial_token(client.post("/trial"))
    client.post("/issue", data={"token": token})
    s = state(client)
    client.post("/fill", data={"order_id": s["orders"][0]["id"], "lots": 1})
    client.post("/cancel", data={"order_id": s["orders"][1]["id"], "lots": 1})
    after = state(client)
    lock_delta = sum(r["lock_delta_cents"] for r in after["ledger"])
    cash_delta = sum(r["cash_delta_cents"] for r in after["ledger"])
    assert after["locked"] == lock_delta
    assert after["cash"] == cash_delta
    assert after["cash"] - after["locked"] == after["available"]


def test_setup_rejects_bad_rows(client):
    resp = client.post("/setup", data={
        "cash": "1000",
        "code": ["AAA"], "held": ["0"], "target": ["100"],
        "lot_size": ["0"], "price": ["1.00"],
    })
    assert resp.status_code == 400

    resp = client.post("/setup", data={
        "cash": "-1",
        "code": ["AAA"], "held": ["0"], "target": ["100"],
        "lot_size": ["100"], "price": ["1.00"],
    })
    assert resp.status_code == 400

    resp = client.post("/setup", data={
        "cash": "1000",
        "code": ["AAA"], "held": ["0"], "target": ["100"],
        "lot_size": ["100"], "price": ["1.234"],
    })
    assert resp.status_code == 400
    assert "目标" in resp.data.decode() or "手" in resp.data.decode()

    resp = client.post("/setup", data={
        "cash": "1000",
        "code": ["AAA", "AAA"], "held": ["0", "0"], "target": ["100", "200"],
        "lot_size": ["100", "100"], "price": ["1.00", "1.00"],
    })
    assert resp.status_code == 400

    resp = client.post("/setup", data={
        "cash": "1000",
        "code": [f"S{i}" for i in range(13)],
        "held": ["0"] * 13, "target": ["100"] * 13,
        "lot_size": ["100"] * 13, "price": ["1.00"] * 13,
    })
    assert resp.status_code == 400
    assert "12" in resp.data.decode()


def test_setup_builds_custom_book(client):
    resp = client.post("/setup", data={
        "cash": "500.25",
        "code": ["AAA", "BBB"], "held": ["0", "100"],
        "target": ["1000", "1000"], "lot_size": ["100", "100"],
        "price": ["2.50", "1.00"],
    })
    assert resp.status_code == 302
    s = state(client)
    assert s["cash"] == 50_025
    assert [r["code"] for r in s["stocks"]] == ["AAA", "BBB"]
    assert s["stocks"][1]["held"] == 100 and s["stocks"][1]["target"] == 1000
    token = trial_token(client.post("/trial"))
    assert client.post("/issue", data={"token": token}).status_code == 302
    issued = state(client)
    assert issued["locked"] > 0
    assert issued["available"] >= 0


def test_reset_demo_restores_sample(client):
    token = trial_token(client.post("/trial"))
    client.post("/issue", data={"token": token})
    assert state(client)["locked"] > 0
    assert client.post("/reset-demo").status_code == 302
    s = state(client)
    assert s["cash"] == 12_000_000
    assert s["locked"] == 0
    assert s["orders"] == []
