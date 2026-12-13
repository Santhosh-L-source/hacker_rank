"""Build case-local tool views and materialize model decisions using the retrieved numbers."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

from schema import Allocation, Analyzed, Creative, Evidence, Proposed, Record, Text
from .calc import (fixed_rollout, get_secondary_rate, minimum_confirmed, num, primary_value,
                   rounded, shared_cap, whole_booking)
from .guardrails import submit_plan


class Proposal(Record):
    allocations: list[Allocation]
    creative_recommendations: list[Creative]
    comparisons: list[Analyzed | Proposed]
    evidence_refs: list[Evidence]
    rationale: Text
    test_result_deadline: Text | None = None


def groups(dossier):
    result = defaultdict(list)
    for d in dossier.performance():
        result[d["scope_id"], d["ad_id"]].append(d)
    return result


def _status(reports):
    statuses = {r["status"] if r else "unavailable" for r in reports}
    if len(statuses) == 1:
        return statuses.pop()
    return "partial_window" if "confirmed" in statuses else "unavailable"


def metric(dossier, key, rows, projection=None):
    r = dossier.request
    scope, ad = key
    spend = sum(num(d["spend_usd"]) for d in rows)
    status = _status(d["outcome"] for d in rows)
    review = _status(d["secondary"] for d in rows)
    count = value = n = total = rate = passed = None
    if projection:
        count, n, total, spend = projection
        value = count
        status = review = "projected"
    elif status == "confirmed":
        count = sum(d["outcome"]["count"] for d in rows)
        limit = dossier.limits.get(key)
        forecast = bool(limit and whole_booking(r) and "signed" in limit["reason"].lower()
                        and "round" in r["question"].lower())
        value, count, spend = primary_value(r, ad, spend, count, limit, forecast=forecast)
        if value is None:
            status = "unavailable"
        elif forecast:
            status = "projected"
    if review == "confirmed":
        n = sum(d["secondary"]["numerator"] for d in rows)
        total = sum(d["secondary"]["denominator"] for d in rows)
    if "partial_window" in (review, status):
        raise ValueError("incomplete or mixed cohorts cannot be pooled")
    op, threshold = r["secondary_operator"], float(r["secondary_limit_pct"])
    if n is not None:
        rate, passed = get_secondary_rate(n, total, op, threshold)
    unit = "count" if r["objective"] == "max_confirmed_outcomes" else "USD"
    primary = dict(name=r["objective"], unit=unit, status=status,
                   value=rounded(value) if value is not None else None)
    secondary = dict(name=r["secondary_metric"], unit="percent", operator=op, limit=threshold,
                     value=rate, status=review, meets_limit=passed)
    if n is not None:
        secondary.update(numerator=n, denominator=total)
    return dict(ad_variant_id=ad, scope={"scope_id": scope}, spend_usd=rounded(spend),
                qualifying_outcomes=count, primary=primary, secondary=secondary)


def calculate(dossier, *, scope_id=None, ad_variant_id=None, allocations=None,
              per_arm_usd=None, fee_usd=0, start_date=None, delivery_days=None, review_days=None):
    """Compute exact outcomes, rate boundaries, rollout balance and optional test feasibility."""
    r = dossier.request
    buys = [Allocation.model_validate(a) for a in (allocations or [])]
    amounts = {a.key: num(a.allocation_usd) for a in buys}
    if len(buys) != len(amounts):
        raise ValueError("duplicate placement")
    projections = fixed_rollout(r, dossier.scopes, amounts)
    available = num(r["budget_usd"]) - sum(amounts.values())
    result = dict(available_after_rollout_usd=rounded(available), placements=[])
    for key, rows in groups(dossier).items():
        if (scope_id and scope_id != key[0]) or (ad_variant_id and ad_variant_id != key[1]):
            continue
        projection = (*projections[key], amounts[key]) if key in projections else None
        try:
            m = metric(dossier, key, rows, projection)
        except ValueError as exc:
            result["placements"].append(dict(scope_id=key[0], ad_variant_id=key[1], unsupported=str(exc)))
            continue
        sec = m["secondary"]
        if sec.get("denominator"):
            boundary = num(sec["limit"]) * sec["denominator"] / 100
            if sec["operator"] == "<=":
                m["max_allowed_numerator"] = int(boundary.to_integral_value(rounding=ROUND_FLOOR))
            else:
                m["min_required_numerator"] = int(boundary.to_integral_value(rounding=ROUND_CEILING))
        if m["primary"]["status"] == "confirmed":
            m["additional_outcomes_needed"] = max(0, minimum_confirmed(r) - m["qualifying_outcomes"])
        result["placements"].append(m)
    if per_arm_usd is not None:
        if min(num(per_arm_usd), num(fee_usd)) < 0:
            raise ValueError("negative test price")
        cost = 2 * num(per_arm_usd) + num(fee_usd)
        result.update(estimated_cost_usd=rounded(cost), fits_budget=cost <= available)
    if start_date:
        if delivery_days is None or review_days is None or min(delivery_days, review_days) < 0:
            raise ValueError("supply nonnegative delivery_days and review_days")
        result["result_date"] = (date.fromisoformat(start_date)
                                 + timedelta(days=delivery_days + review_days)).isoformat()
    return result


def overview(dossier):
    """Do not send the entire campaign catalog or every historical snapshot by default."""
    r = dossier.request
    group, cap = shared_cap(r)
    rows = []
    options = []
    metrics = calculate(dossier)["placements"]
    for m in metrics:
        if "primary" not in m:
            continue
        scope, ad = m["scope"]["scope_id"], m["ad_variant_id"]
        s = dossier.scopes[scope]
        limit = dossier.limits.get((scope, ad), {})
        ceilings = [c for c in (s["max_spend_usd"], limit.get("max_spend_usd")) if c is not None]
        if not s["eligible"] or not ceilings or min(ceilings) <= 0 or limit.get("remaining_capacity") == 0:
            continue
        if m["secondary"]["meets_limit"] is not True or m.get("additional_outcomes_needed", 0):
            continue
        if m["primary"]["value"] is None or m["primary"]["value"] <= 0:
            continue
        options.append(dict(scope_id=scope, region=s["region"], ad_variant_id=ad,
                            ceiling_usd=min(ceilings), primary=m["primary"]["value"],
                            secondary_pct=m["secondary"]["value"]))
    for d in dossier.deliveries:
        row = {k: d[k] for k in ("delivery_id", "scope_id", "ad_id", "delivery_date", "spend_usd",
                                 "reference")}
        row["reports"] = [{k: v for k, v in t.items() if k != "delivery_id" and v is not None}
                          for t in d["reports"] if t.get("stage") == "funnel"
                          or t is d["outcome"] or t is d["secondary"]]
        ad = dossier.ads[d["ad_id"]]
        row.update(brand=ad["brand"], media=ad["media_path"] or "copy only", source=ad["ad_source"])
        rows.append(row)
    catalog = {i: {"copy": a["ad_copy"], "cta": a["cta"]} for i, a in dossier.ads.items()
               if any(d["ad_id"] == i for d in rows)}
    return dict(request=r, historical_candidates=options, scopes=list(dossier.scopes.values()),
                active_limits=list(dossier.limits.values()), ads=catalog,
                deliveries=rows, comparison_ids=sorted({t["comparison_id"] for t in dossier.tests}),
                video_deliveries=sorted({s["delivery_id"] for s in dossier.segments}),
                shared_cap_usd=float(cap) if cap is not None else None, shared_ads=sorted(group),
                minimum_confirmed=minimum_confirmed(r), metrics=metrics)


def get_delivery_details(dossier, delivery_id):
    row = next((d for d in dossier.deliveries if d["delivery_id"] == delivery_id), None)
    if row is None:
        raise ValueError("delivery not in this case's cutoff evidence")
    return dict(delivery=row, ad=dossier.ads[row["ad_id"]], scope=dossier.scopes[row["scope_id"]])


def get_ab_test_and_video_metrics(dossier, comparison_id=None):
    tests = [t for t in dossier.tests if not comparison_id or t["comparison_id"] == comparison_id]
    if comparison_id and not tests:
        raise ValueError("unknown or unpublished comparison")
    return dict(arms=tests, isolated_design={t["comparison_id"]: dossier.isolated_test(t["comparison_id"])
                                             for t in tests}, segments=dossier.segments)


def materialize(dossier, proposal):
    """The model chooses the purchases, explanations and experiments. Never repair a CSV row."""
    r = dossier.request
    amounts = {a.key: num(a.allocation_usd) for a in proposal.allocations}
    if proposal.test_result_deadline:
        date.fromisoformat(proposal.test_result_deadline)
    projections = fixed_rollout(r, dossier.scopes, amounts)
    refs = {r["case_id"]: "Request, outcome definition, cutoff and remaining budget."}
    metrics = []
    for key, rows in groups(dossier).items():
        # Ineligible audiences stay in the evidence view for explaining exclusions.
        if not dossier.scopes[key[0]]["eligible"]:
            continue
        projection = (*projections[key], amounts[key]) if key in projections else None
        try:
            m = metric(dossier, key, rows, projection)
        except ValueError:
            if key in amounts:
                raise
            continue
        metrics.append(m)
        scope, ad = key
        refs[scope] = f"{dossier.scopes[scope]['region']} eligibility and placement ceiling."
        if key in dossier.limits:
            refs[dossier.limits[key]["limit_id"]] = f"Current clearance for {ad} in {scope}."
        for d in rows:
            refs[d["delivery_id"]] = f"{ad} in {scope}, USD {d['spend_usd']} historical spend."
            for name in ("outcome", "secondary"):
                row = d[name]
                if row:
                    refs[row["report_id"]] = f"{d['delivery_id']} {name} ({row['status']})."
    for c in proposal.comparisons:
        if c.status == "analyzed":
            refs[c.comparison_id] = "Recorded assignments and treatment changes."
    for c in proposal.creative_recommendations:
        if c.ad_variant_id:
            refs[c.ad_variant_id] = c.reference or c.element
        if c.source_id:
            refs[c.source_id] = c.reason or c.reference or c.element
    for ref in proposal.evidence_refs:
        refs[ref.source_id] = ref.detail
    data = dict(case_id=r["case_id"], allocations_json=proposal.allocations,
                unallocated_budget_usd=rounded(num(r["budget_usd"]) - sum(amounts.values())),
                decision_metrics_json=metrics, creative_recommendations_json=proposal.creative_recommendations,
                comparisons_json=proposal.comparisons, evidence_refs_json=[dossier.cite(k, v) for k, v in refs.items()],
                rationale=proposal.rationale)
    return submit_plan(data, dossier, result_deadline=proposal.test_result_deadline)
