"""Exact contract arithmetic. Never compare rounded rates."""
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN


def num(value):
    if value is None or isinstance(value, bool):
        raise ValueError("a numeric amount is required")
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("non-finite amount")
    return result


def rounded(value):
    # Published sample metrics use nearest-even on exact half-cent/percentage ties.
    return float(num(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))


def cost_per_outcome(spend, outcomes):
    if num(spend) < 0 or outcomes < 0:
        raise ValueError("negative spend or outcomes")
    return None if outcomes == 0 else num(spend) / outcomes


def project_block(price, spend, outcomes):
    if num(spend) <= 0 or num(price) < 0 or outcomes < 0:
        raise ValueError("invalid projection inputs")
    return int((num(price) * outcomes) // num(spend))


def net_value(outcomes, contribution, incentive, price):
    if outcomes < 0 or num(price) < 0 or num(incentive) < 0:
        raise ValueError("negative quantity, price or incentive")
    return outcomes * (num(contribution) - num(incentive)) - num(price)


def quoted_test_cost(request, limits):
    """Minimum from an explicit per-arm quote. Multiple priced slots need separate review."""
    terms = [request["question"], *(l["reason"] for l in limits.values())]
    costs = set()
    for text in terms:
        for price in re.findall(r"\$(\d+(?:\.\d+)?)(?: of media)?[ -](?:per|for each)[ -]arm\b", text, re.I):
            setup = re.search(r"(?:one-time|setup is) \$(\d+(?:\.\d+)?)", text, re.I)
            costs.add(2 * num(price) + (num(setup[1]) if setup else 0))
    return costs.pop() if len(costs) == 1 else None


def get_secondary_rate(numerator, denominator, operator, limit):
    if operator not in ("<=", ">="):
        raise ValueError("unknown operator")
    if numerator is None or not denominator:
        return None, None
    if not 0 <= numerator <= denominator or not 0 <= num(limit) <= 100:
        raise ValueError("invalid rate")
    target = num(limit) * denominator
    passes = 100 * numerator <= target if operator == "<=" else 100 * numerator >= target
    return rounded(num(100) * numerator / denominator), passes


@dataclass(frozen=True)
class Term:
    effective_on: str
    amount: Decimal
    reported_on: str | None = None
    expires_on: str | None = None


def effective_amount(terms, as_of):
    date.fromisoformat(as_of)
    active = [t for t in terms if t.effective_on <= as_of and
              (t.reported_on or t.effective_on) <= as_of]
    if not active:
        return None
    last = max(active, key=lambda t: (t.effective_on, t.reported_on or t.effective_on))
    if last.expires_on and last.expires_on < as_of:
        return None
    return num(last.amount)


def shared_cap(request):
    q = request["question"]
    group = re.search(r"shared cap covers ([^.]+)", q, re.I)
    if not group:
        return set(), None
    ads = set(re.findall(r"\bad_\d+\b", group[1]))
    revisions = re.findall(r"shared cap published and effective on (\d{4}-\d\d-\d\d)"
                           r" (?:is|was|will be) \$([\d.]*\d)", q, re.I)
    amount = effective_amount([Term(d, num(v)) for d, v in revisions], request["as_of"])
    if not ads or amount is None:
        raise ValueError("missing signed shared limit")
    return ads, amount


def fixed_rollout(request, scopes, allocations):
    """Check signed option prices and return projected counts, without choosing an option."""
    q = request["question"]
    if "fixed booking options" not in q.lower() or not allocations:
        return {}
    # A standalone line gives price, ad, market, orders, installs and uninstalls.
    standalone = {}
    for price, ad, region, count, starts, losses in re.findall(
            r"spend \$(\d+(?:\.\d+)?) on (ad_\d+) in (.+?) for (\d+) qualifying orders "
            r"from (\d+) installs with (\d+) expected uninstalls?", q, re.I):
        standalone[region, ad] = (num(price), int(count), int(losses), int(starts))

    # The signed bundle quotes its reviewed populations separately, by market.
    bundle = {}
    for region, ad in standalone:
        line = re.search(r"\$(\d+(?:\.\d+)?) on " + re.escape(f"{region} {ad}") + r" for (\d+)", q)
        review = re.search(r"(\d+)(?: uninstalls?)? from (\d+) " + re.escape(region) + r" installs", q)
        if line and review:
            bundle[region, ad] = (num(line[1]), int(line[2]), int(review[1]), int(review[2]))
    selected = {(scopes[s]["region"], ad): (s, ad) for s, ad in allocations}
    if len(selected) != len(allocations) or not selected.keys() <= standalone.keys():
        raise ValueError("unknown or duplicate signed booking")
    if all(allocations[key] == standalone[k][0] for k, key in selected.items()):
        terms = standalone
    elif (selected.keys() == bundle.keys() == standalone.keys()
          and all(allocations[key] == bundle[k][0] for k, key in selected.items())):
        terms = bundle
    else:
        raise ValueError("cannot combine, split or prorate overlapping bookings")
    local = re.search(r"(\d+(?:\.\d+)?)% uninstall cap in every funded market", q, re.I)
    losses = starts = 0
    for k in selected:
        _, _, n, total = terms[k]
        if local and not get_secondary_rate(n, total, "<=", local[1])[1]:
            raise ValueError("projected market cap exceeded")
        losses += n
        starts += total
    if not get_secondary_rate(losses, starts, request["secondary_operator"], request["secondary_limit_pct"])[1]:
        raise ValueError("combined projected rate fails")
    return {key: (terms[k][1], losses, starts) for k, key in selected.items()}


def contribution(request, ad_id, limit=None):
    """Extract explicit finance numbers only. No inference from ad names or peers."""
    if request["outcome_value_usd"] not in (None, ""):
        return num(request["outcome_value_usd"])
    terms = []
    for match in re.finditer(r"contribution terms published and effective on "
                             r"(\d{4}-\d\d-\d\d)([^.!?]*(?:\.\d+[^.!?]*)*)", request["question"], re.I):
        for amount, ad in re.findall(r"\$(\d+(?:\.\d+)?)(?: per qualifying unit)? for (ad_\d+)", match[2]):
            if ad == ad_id:
                terms.append(Term(match[1], num(amount)))
    if limit:
        amount = re.search(r"contribution is \$(\d+(?:\.\d+)?) per qualifying order", limit["reason"], re.I)
        if amount:
            terms.append(Term(limit["effective_on"], num(amount[1]), limit["reported_on"]))
    return effective_amount(terms, request["as_of"])


def minimum_confirmed(request):
    match = re.search(r"at least (\d+) confirmed outcomes", request["question"], re.I)
    return int(match[1]) if match else 1


def whole_booking(request):
    q = request["question"].lower()
    return ("no partial blocks" in q or "full-budget alternatives" in q or
            "contribution terms published and effective" in q)


def primary_value(request, ad_id, spend, outcomes, limit=None, *, forecast=False):
    """Return (metric, count, cost basis). Historical sample metrics stay historical."""
    objective = request["objective"]
    price = num(spend)
    if forecast:
        if not limit or not whole_booking(request):
            raise ValueError("no signed block for projection")
        price = num(limit["max_spend_usd"])
        outcomes = project_block(price, spend, outcomes)
    if objective == "cost_per_outcome":
        value = cost_per_outcome(price, outcomes)
    elif objective == "max_confirmed_outcomes":
        value = num(outcomes)
    elif objective == "net_value":
        per_unit = contribution(request, ad_id, limit)
        if per_unit is None:
            raise ValueError("missing current contribution term")
        value = net_value(outcomes, per_unit, request["incentive_cost_usd"] or 0, price)
    else:
        raise ValueError("unknown objective")
    return value, outcomes, price
