"""Recheck the proposed plan against retrieved evidence, never the planner's arithmetic."""
from collections import Counter
from decimal import Decimal
import re

from schema import Plan
from .calc import (fixed_rollout, get_secondary_rate, minimum_confirmed, num, primary_value,
                   quoted_test_cost, shared_cap, whole_booking)


class PlanError(ValueError):
    """The agent can repair a rejected proposal using the returned diagnostic."""


def check(condition, message):
    if not condition:
        raise PlanError(message)


def _measurement(rows, name):
    values = [d[name] for d in rows]
    statuses = {r["status"] if r else "unavailable" for r in values}
    if len(statuses) != 1:
        return "partial_window" if "confirmed" in statuses else "unavailable"
    return statuses.pop()


def _metric_check(dossier, metric, funded, cited, projection):
    request = dossier.request
    scope, ad = metric.key
    rows = dossier.performance(ad_id=ad, scope_id=scope, include_references=not funded)
    check(rows, f"missing performance for {metric.key}")
    p, s = metric.primary, metric.secondary
    check(p.name == request["objective"], "objective mismatch")
    check(s.name == request["secondary_metric"] and s.operator == request["secondary_operator"]
          and num(s.limit) == num(request["secondary_limit_pct"]), "secondary rule mismatch")
    if projection:
        count, n, total = projection
        check(request["case_id"] in cited, "cite the signed booking terms")
        check(p.status == s.status == "projected" and p.value == count, "wrong fixed projection")
        check(metric.qualifying_outcomes in (None, count), "wrong planned count")
        check(metric.spend_usd in (None, float(funded)), "wrong booking price")
        status = "projected"
    else:
        status = _measurement(rows, "secondary")
    check(s.status == status, f"{metric.key} expected secondary status {status}")
    if status == "confirmed":
        n = sum(d["secondary"]["numerator"] for d in rows)
        total = sum(d["secondary"]["denominator"] for d in rows)
    if status in ("confirmed", "projected"):
        _, passes = get_secondary_rate(n, total, s.operator, s.limit)
        check(abs(num(s.value) * total - 100 * n) <= Decimal("0.005") * total,
              f"secondary value differs for {metric.key}")
        check(s.meets_limit is passes, "secondary check differs from raw rate")
        if "numerator" in s.model_fields_set:
            check(s.numerator == n and s.denominator == total, "secondary counts differ")
    if projection:
        return
    if funded:
        check(status == "confirmed" and s.meets_limit is True, "secondary not settled or fails")
    status = _measurement(rows, "outcome")
    if status != "confirmed":
        check(not funded and p.status == status and metric.qualifying_outcomes is None,
              "no settled qualifying outcome")
        return
    count = sum(d["outcome"]["count"] for d in rows)
    spend = sum(num(d["spend_usd"]) for d in rows)
    limit = dossier.limits.get(metric.key)
    forecast = p.status == "projected"
    value, reported_count, price = primary_value(request, ad, spend, count, limit, forecast=forecast)
    expected = "projected" if forecast else "confirmed" if value is not None else "unavailable"
    check(p.status == expected, f"expected primary status {expected}")
    if value is not None:
        check(abs(num(p.value) - value) <= Decimal("0.005"), f"wrong primary for {metric.key}")
    if "spend_usd" in metric.model_fields_set:
        check(num(metric.spend_usd) == price, "incorrect spend basis")
    if "qualifying_outcomes" in metric.model_fields_set:
        check(metric.qualifying_outcomes == reported_count, "incorrect qualifying count")
    if funded:
        for delivery in rows:
            for name in ("outcome", "secondary"):
                check(delivery[name]["report_id"] in cited, f"uncited funded {name} report")
        check(count >= minimum_confirmed(request), "insufficient confirmed outcomes")
        if whole_booking(request) and limit:
            value, _, _ = primary_value(request, ad, spend, count, limit, forecast=True)
        check(value is not None and value > 0, "unsupported or nonpositive economic return")


def _check_comparisons(plan, dossier, cited, result_deadline):
    causal = re.compile(r"\b(caused|causes|causal lift|directly led to|drove the increase)\b", re.I)
    supported = set()
    price = quoted_test_cost(dossier.request, dossier.limits)
    if price is not None:
        check(any(c.status == "proposed" for c in plan.comparisons_json),
              "include the requested priced test proposal")
    for comparison in plan.comparisons_json:
        if comparison.status == "analyzed":
            arms = {t["arm_id"] for t in dossier.tests if t["comparison_id"] == comparison.comparison_id}
            check(arms and arms == set(comparison.arms), "missing or unknown completed arms")
            check(comparison.comparison_id in cited, "uncited comparison")
            if len(comparison.varied) == 1 and dossier.isolated_test(comparison.comparison_id):
                supported.add(comparison.comparison_id)
            elif causal.search(comparison.finding):
                raise PlanError("describe the observed difference without causal attribution")
        else:
            check(len(comparison.varied) == 1, "propose one isolated change per test")
            if price is not None:
                check(comparison.estimated_cost_usd is not None and num(comparison.estimated_cost_usd) == price,
                      f"test minimum including both arms and setup must be USD {price}")
            check((comparison.fits_deadline is not None) == bool(result_deadline),
                  "include fits_deadline exactly when a test-result deadline is specified")
            if comparison.available_for_test_usd is not None:
                check(comparison.available_for_test_usd == plan.unallocated_budget_usd,
                      "test balance must equal unused rollout budget")
    if causal.search(plan.rationale):
        check(len(supported) == 1, "causal attribution requires one cited isolated comparison")
    for c in plan.creative_recommendations_json:
        check(c.ad_variant_id is None or c.ad_variant_id in dossier.ads, "unknown creative")
        if c.source_id:
            check(c.source_id in cited, "uncited creative source")


def submit_plan(plan, dossier, *, result_deadline=None):
    """Validate and return a typed plan, or raise a repairable ValueError."""
    plan = Plan.model_validate(plan.model_dump(exclude_unset=True) if isinstance(plan, Plan) else plan)
    r = dossier.request
    check(plan.case_id == r["case_id"], "wrong case")
    cited = {ref.source_id for ref in plan.evidence_refs_json}
    check(cited, "missing evidence references")
    for source_id in cited:
        check(source_id in dossier.sources, f"source not retrieved: {source_id}")
        record = dossier.sources[source_id]
        for row in record if isinstance(record, list) else [record]:
            if isinstance(row, dict):
                for key in ("reported_on", "effective_on", "delivery_date"):
                    check((row.get(key) or "") <= r["as_of"], f"future source: {source_id}")
    allocated = {a.key: num(a.allocation_usd) for a in plan.allocations_json}
    budget = num(r["budget_usd"])
    check(sum(allocated.values()) + num(plan.unallocated_budget_usd) == budget, "budget mismatch")
    group, shared_limit = shared_cap(r)
    if group:
        check(sum(v for (_, ad), v in allocated.items() if ad in group) <= shared_limit,
              "shared cap exceeded")
    totals = Counter()
    metrics = {m.key: m for m in plan.decision_metrics_json}
    if whole_booking(r):
        check(len(allocated) <= 1, "at most one complete booking")
    for key, amount in allocated.items():
        scope_id, ad_id = key
        scope, ad = dossier.scopes.get(scope_id), dossier.ads.get(ad_id)
        check(scope and scope["case_id"] == r["case_id"] and scope["eligible"] == 1,
              f"ineligible scope: {scope_id}")
        check(ad and ad["campaign_id"] == r["campaign_id"] and ad["ad_source"] == "campaign",
              f"ineligible ad: {ad_id}")
        check(key in metrics, "missing decision metric for funded placement")
        totals[scope_id] += amount
        cap = scope["max_spend_usd"]
        check(cap is None or totals[scope_id] <= num(cap), "scope cap exceeded")
        limit = dossier.limits.get(key)
        if limit:
            check(max(limit["effective_on"], limit["reported_on"]) <= r["as_of"],
                  "ad limit not yet in force")
            check(amount <= num(limit["max_spend_usd"]), "ad limit exceeded")
            check(limit["remaining_capacity"] != 0, "no remaining capacity")
        check(cap is not None or limit is not None, "no signed spend room")
        if whole_booking(r):
            if "contribution terms published and effective" in r["question"].lower():
                check(amount == budget, "one full budget block required")
            else:
                check(limit and "signed" in limit["reason"].lower()
                      and amount == num(limit["max_spend_usd"]), "whole signed block required")
        inspection = dossier.inspections.get(ad_id, {})
        check(not inspection.get("mismatch"), "creative contradicts placement terms")
    projections = fixed_rollout(r, dossier.scopes, allocated)
    for key, metric in metrics.items():
        _metric_check(dossier, metric, allocated.get(key), cited, projections.get(key))
    _check_comparisons(plan, dossier, cited, result_deadline)
    return plan
