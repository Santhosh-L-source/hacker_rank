import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest

from schema import HEADER, Plan, validate_csv, validate_row
from tools import get_case_dossier, submit_plan
from tools.calc import (Term, contribution, cost_per_outcome, effective_amount, fixed_rollout, get_secondary_rate,
                        net_value, primary_value, project_block, shared_cap)
from tools.dossier import DATA, report_status, requests


def records(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


GOLD = records("sample_output.csv")
SCORED = records("marketing_requests.csv")
SPECIAL = [r for r in SCORED if r["objective"] != "cost_per_outcome"]


def test_sample_inventory():
    assert len(GOLD) == 37
    assert len(SCORED) == 500
    assert {r["case_id"] for r in GOLD} == {r["case_id"] for r in records("sample_marketing_requests.csv")}
    assert set(requests()) == {r["case_id"] for r in GOLD + SCORED}
    assert len(requests()) == 537
    assert len(SPECIAL) == 82
    assert tuple(GOLD[0]) == HEADER
    assert sum(len(json.loads(row["allocations_json"])) for row in GOLD) == 59


def test_csv_file_contract(tmp_path):
    path = tmp_path / "plans.csv"
    plans = [validate_row(row) for row in GOLD]
    expected = {p.case_id: p for p in plans}
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(p.csv_row() for p in plans)
    assert validate_csv(path, expected) == expected
    with pytest.raises(ValueError, match="coverage"):
        validate_csv(path, list(expected)[1:])
    data = path.read_bytes()
    path.write_bytes(data + data.splitlines(keepends=True)[1])
    with pytest.raises(ValueError, match="duplicate case"):
        validate_csv(path, expected)
    path.write_bytes(data.replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="LF"):
        validate_csv(path, expected)


@pytest.mark.parametrize("row", GOLD, ids=lambda r: r["case_id"])
def test_gold(row):
    plan = validate_row(row)
    assert validate_row({k: str(v) for k, v in plan.csv_row().items()}) == plan
    dossier = get_case_dossier(plan.case_id)
    assert submit_plan(plan, dossier) == plan


@pytest.mark.parametrize("r", SPECIAL, ids=lambda r: r["case_id"])
def test_non_default_objectives(r):
    dossier = get_case_dossier(r["case_id"])
    checks = 0
    for d in dossier.performance():
        ad, scope = d["ad_id"], d["scope_id"]
        if not dossier.scopes[scope]["eligible"]:
            continue
        o = d["outcome"]
        if not o or o["status"] != "confirmed":
            continue
        limit = dossier.limits.get((scope, ad))
        if "round" in r["question"].lower() and not (limit and "signed" in limit["reason"].lower()):
            continue
        is_forecast = "round" in r["question"].lower()
        value, count, price = primary_value(r, ad, d["spend_usd"], o["count"], limit,
                                            forecast=is_forecast)
        if is_forecast:
            assert price == Decimal(str(limit["max_spend_usd"]))
            assert count == (int(price * 100) * o["count"]) // int(Decimal(str(d["spend_usd"])) * 100)
        else:
            assert count == o["count"] and price == Decimal(str(d["spend_usd"]))
        if r["objective"] == "net_value":
            unit = contribution(r, ad, limit)
            assert unit is not None
            assert value == count * unit - count * Decimal(r["incentive_cost_usd"] or 0) - price
        else:
            assert value == count
        checks += 1
    assert checks, "no eligible settled rows checked"


def test_signed_terms_and_projection():
    from tools.calc import rounded
    assert rounded("5.125") == 5.12 and rounded("5.135") == 5.14
    terms = [Term("2026-01-01", Decimal(8)), Term("2026-01-02", Decimal(9)),
             Term("2026-01-03", Decimal(500)), Term("2026-01-02", Decimal(12), "2026-01-04")]
    assert effective_amount(terms, "2026-01-02") == 9
    assert effective_amount([Term("2026-01-01", Decimal(9), expires_on="2026-01-02")],
                            "2026-01-03") is None
    assert project_block(79, 40, 5) == 9
    assert project_block(0.3, 0.1, 1) == 3
    assert cost_per_outcome(11, 0) is None
    with pytest.raises(ValueError):
        project_block(20, 0, 4)
    assert net_value(9, "14.50", "2.50", 79) == 29
    assert get_secondary_rate(1, 3, "<=", "33.33") == (33.33, False)
    assert get_secondary_rate(3, 4, ">=", 75) == (75, True)
    assert get_secondary_rate(0, 4, "<=", 0) == (0, True)
    assert get_secondary_rate(0, 0, "<=", 5) == (None, None)


def test_partial_and_pending():
    row = {"reported_on": "2026-02-01", "settles_on": "2026-02-04", "count": None}
    assert report_status(row, "2026-02-02") == "pending"
    assert report_status(dict(row, count=2), "2026-02-02") == "partial_window"
    assert report_status(dict(row, count=0), "2026-02-04") == "confirmed"
    assert report_status(row, "2026-01-30") == "unavailable"
    assert report_status(None, "2026-02-04") == "unavailable"
    assert report_status(dict(row, count=0, measurement_definition="Final day is a partial export."),
                         "2026-02-04") == "partial_window"


def test_all_sql_cutoffs():
    exposed = 0
    for r in SCORED:
        d = get_case_dossier(r["case_id"])
        assert d.brief and d.scopes and d.performance()
        for record in d.sources.values():
            for row in record if isinstance(record, list) else [record]:
                if isinstance(row, dict):
                    for key in ("reported_on", "delivery_date", "effective_on"):
                        assert (row.get(key) or "") <= r["as_of"]
        exposed += bool(d.limits)
    assert exposed > 0


def test_reject_invalid_contract():
    original = validate_row(GOLD[0]).model_dump(exclude_unset=True)
    for bad in (True, -1, 1.001, float("nan"), "50"):
        with pytest.raises(ValueError):
            Plan.model_validate(dict(original, unallocated_budget_usd=bad))
    for key in ("allocations_json", "decision_metrics_json", "creative_recommendations_json",
                "comparisons_json", "evidence_refs_json"):
        with pytest.raises(ValueError):
            Plan.model_validate(dict(original, **{key: [dict(original[key][0], claim_grade="A")]}))
    with pytest.raises(ValueError):
        validate_row(dict(GOLD[0], comparisons_json='[{"status":"proposed","status":null}]'))
    with pytest.raises(ValueError):
        validate_row(dict(GOLD[0], allocations_json="[ ]"))
    with pytest.raises(ValueError):
        validate_row(dict(reversed(list(GOLD[0].items()))))


def test_guard_mutations():
    plan = validate_row(GOLD[0])
    d = get_case_dossier(plan.case_id)
    with pytest.raises(ValueError, match="budget"):
        submit_plan(plan.model_copy(update={"unallocated_budget_usd": 0.0}), d)
    with pytest.raises(ValueError, match="retrieved"):
        submit_plan(dict(plan.model_dump(exclude_unset=True),
                         evidence_refs_json=[dict(source_id="absent", detail="x")]), d)
    a = plan.allocations_json[0]
    scope = d.scopes[a.scope.scope_id]
    previous = scope["max_spend_usd"]
    scope["max_spend_usd"] = a.allocation_usd - 1
    with pytest.raises(ValueError, match="scope cap"):
        submit_plan(plan, d)
    scope["max_spend_usd"] = previous
    d.limits[a.key]["max_spend_usd"] = a.allocation_usd - 1
    with pytest.raises(ValueError, match="ad limit"):
        submit_plan(plan, d)


def test_no_embedded_ids():
    import re
    root = Path(__file__).resolve().parents[1]
    ids = set(requests())
    import sqlite3
    with sqlite3.connect((DATA / "ads.sqlite").as_uri() + "?mode=ro", uri=True) as conn:
        ids.update(row[0] for row in conn.execute("SELECT ad_id FROM ads"))
    for source in root.rglob("*.py"):
        matches = re.findall(r"\b(?:case|ad)_\d+\b", source.read_text(encoding="utf-8"))
        assert not ids.intersection(matches), source


@pytest.mark.parametrize("unit,expected", [(11, 0), (10, -10), (12, 10)])
def test_net_abstention_and_whole_booking(unit, expected):
    from tools.dossier import Dossier
    price = 90
    r = dict(case_id="request", campaign_id="campaign", question="Full-budget alternatives.",
             objective="net_value", budget_usd=price, outcome_value_usd="", incentive_cost_usd=2,
             secondary_metric="returns", secondary_operator="<=", secondary_limit_pct=5, as_of="2026-01-02")
    limit = dict(max_spend_usd=price, remaining_capacity=None, reported_on=r["as_of"],
                 effective_on=r["as_of"], reason="Signed terms. Contribution is $%s per qualifying order." % unit)
    row = dict(ad_id="variant", scope_id="scope", spend_usd=price, reference=False,
               secondary=dict(status="confirmed", numerator=0, denominator=10, report_id="review"),
               outcome=dict(status="confirmed", count=10, report_id="result"))
    d = Dossier(r, "", {"scope": dict(eligible=1, case_id="request", max_spend_usd=price)},
                {"variant": dict(ad_source="campaign", campaign_id="campaign")},
                {("scope", "variant"): limit}, [row], [], [],
                {"support": limit, "review": row["secondary"], "result": row["outcome"]})
    place = dict(scope={"scope_id": "scope"}, ad_variant_id="variant")
    metric = dict(**place, primary=dict(name="net_value", status="projected", unit="USD", value=expected),
                  secondary=dict(name="returns", status="confirmed", value=0, unit="percent",
                                 operator="<=", limit=5, meets_limit=True))
    plan = dict(case_id="request", allocations_json=[dict(**place, allocation_usd=price)],
                unallocated_budget_usd=0, decision_metrics_json=[metric],
                evidence_refs_json=[dict(source_id=k, detail="signed booking and history") for k in d.sources],
                creative_recommendations_json=[], comparisons_json=[], rationale="Signed booking.")
    if expected <= 0:
        with pytest.raises(ValueError, match="nonpositive"):
            submit_plan(plan, d)
        submit_plan(dict(plan, allocations_json=[], unallocated_budget_usd=price), d)
    else:
        submit_plan(plan, d)
    plan["allocations_json"][0]["allocation_usd"] -= 1
    with pytest.raises(ValueError, match="whole"):
        submit_plan(dict(plan, unallocated_budget_usd=1), d)


def test_shared_cap_as_of():
    group_ids = [f"ad_{n}" for n in (800001, 800002)]
    question = (f"The shared cap covers {group_ids[0]} and {group_ids[1]} together. "
                "The shared cap published and effective on 2026-02-01 was $90. "
                "The shared cap published and effective on 2026-02-04 is $20.")
    group, cap = shared_cap(dict(question=question, as_of="2026-02-03"))
    assert group == set(group_ids) and cap == 90


@pytest.mark.parametrize("r", [r for r in SPECIAL if "fixed booking options" in r["question"]],
                         ids=lambda r: r["case_id"])
def test_fixed_rollout(r):
    import re
    d = get_case_dossier(r["case_id"])
    offers = re.findall(r"spend \$(\d+) on (ad_\d+) in (\w+) for", r["question"])
    placements = {(next(s for s in d.scopes if d.scopes[s]["region"] == region), ad): int(price)
                  for price, ad, region in offers}
    assert len(placements) == 2
    first, second = placements
    with pytest.raises(ValueError, match="prorate"):
        fixed_rollout(r, d.scopes, {first: 42})
    with pytest.raises(ValueError, match="rate|market"):
        fixed_rollout(r, d.scopes, {first: 60})
    if "every funded market" in r["question"]:
        with pytest.raises(ValueError, match="market"):
            fixed_rollout(r, d.scopes, placements)
    else:
        assert fixed_rollout(r, d.scopes, placements) == {first: (12, 4, 40), second: (8, 4, 40)}
    bundle = {first: 42, second: 58}
    assert fixed_rollout(r, d.scopes, bundle) == {first: (10, 2, 30), second: (7, 2, 30)}
    places = [dict(scope={"scope_id": scope}, ad_variant_id=ad) for scope, ad in bundle]
    plan = dict(case_id=r["case_id"], rationale="Bundle projects 17 orders at 2 of 30 uninstalls.",
                allocations_json=[dict(p, allocation_usd=v) for p, v in zip(places, bundle.values())],
                unallocated_budget_usd=20, creative_recommendations_json=[], comparisons_json=[],
                evidence_refs_json=[d.cite(r["case_id"], "signed bundle, price and forecasts")],
                decision_metrics_json=[
                    dict(p, primary=dict(name=r["objective"], unit="count", value=n, status="projected"),
                         secondary=dict(name=r["secondary_metric"], value=6.67, unit="percent",
                                        numerator=2, denominator=30, status="projected", limit=10,
                                        operator="<=", meets_limit=True))
                    for p, n in zip(places, (10, 7))])
    submit_plan(plan, d)
    plan["decision_metrics_json"][0]["primary"]["value"] += 1
    with pytest.raises(ValueError, match="projection"):
        submit_plan(plan, d)


def test_signed_contribution_cutoff_and_shorthand():
    first, second = (f"ad_{i}" for i in (700001, 700002))
    r = dict(question=f"Signed contribution terms published and effective on 2026-01-01 are "
                      f"$19.50 per qualifying unit for {first} and $25 for {second}. "
                      f"Contribution terms published and effective on 2026-01-03 are $40 for {first}.",
             as_of="2026-01-02", outcome_value_usd="")
    assert contribution(r, first) == Decimal("19.50")
    assert contribution(r, second) == 25
    assert contribution(dict(r, as_of="2026-01-03"), first) == 40
    assert contribution(dict(r, as_of="2025-12-31"), second) is None


def test_funded_evidence_and_secondary_are_rechecked():
    plan = validate_row(GOLD[0])
    d = get_case_dossier(plan.case_id)
    scope, ad = plan.allocations_json[0].key
    row = d.performance(scope_id=scope, ad_id=ad)[0]
    source = row["secondary"]["report_id"]
    refs = [e for e in plan.evidence_refs_json if e.source_id != source]
    with pytest.raises(ValueError, match="uncited funded secondary"):
        submit_plan(plan.model_copy(update={"evidence_refs_json": refs}), d)
    row["secondary"]["reported_on"] = "2100-01-01"
    with pytest.raises(ValueError, match="future source"):
        submit_plan(plan, d)
    row["secondary"]["reported_on"] = d.request["as_of"]
    row["secondary"]["numerator"] = row["secondary"]["denominator"]
    with pytest.raises(ValueError, match="secondary value"):
        submit_plan(plan, d)
    with pytest.raises(ValueError, match="cannot extend"):
        get_case_dossier(plan.case_id, as_of="2100-01-01")


def test_causal_guard_rejects_confounded_and_nonconcurrent_arms():
    from copy import deepcopy
    examples = [validate_row(row) for row in GOLD if '"analyzed"' in row["comparisons_json"]]
    assert len(examples) == 2
    for plan in examples:
        d = get_case_dossier(plan.case_id)
        comparison = next(c for c in plan.comparisons_json if c.status == "analyzed")
        assert d.isolated_test(comparison.comparison_id) == (len(comparison.varied) == 1)
        edited = deepcopy(plan)
        edited.rationale = "The single change caused the improvement."
        if len(comparison.varied) == 1:
            submit_plan(edited, d)
            first = d.sources[comparison.comparison_id][0]
            d.sources[first["delivery_id"]]["delivery_date"] = "2020-01-01"
        with pytest.raises(ValueError, match="causal"):
            submit_plan(edited, d)
