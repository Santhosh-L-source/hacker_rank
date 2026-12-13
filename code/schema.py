"""CSV boundary. Keep trace-only properties out of the public plan."""
import csv
import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Money = Annotated[float, Field(ge=0, multiple_of=0.01)]
Count = Annotated[int, Field(ge=0)]
Percent = Annotated[float, Field(ge=0, le=100)]
Status = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Scope(Record):
    scope_id: Text


class Placement(Record):
    ad_variant_id: Text
    scope: Scope

    @property
    def key(self):
        return self.scope.scope_id, self.ad_variant_id


class Allocation(Placement):
    allocation_usd: Annotated[Money, Field(gt=0)]


class Metric(Record):
    name: Text
    value: float | None
    unit: Text
    status: Status

    @model_validator(mode="after")
    def check_value(self) -> Self:
        if (self.value is None) != (self.status in {"pending", "unavailable"}):
            raise ValueError("only pending and unavailable metrics have null value")
        return self


class Primary(Metric):
    name: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    unit: Literal["USD", "count"]

    @model_validator(mode="after")
    def check_unit(self) -> Self:
        if (self.unit == "count") != (self.name == "max_confirmed_outcomes"):
            raise ValueError("wrong objective unit")
        if self.value is not None:
            if self.name != "net_value" and self.value < 0:
                raise ValueError("negative count or cost")
            if self.unit == "count" and not self.value.is_integer():
                raise ValueError("fractional outcome count")
        return self


class Secondary(Metric):
    unit: Literal["percent"]
    value: Percent | None
    operator: Literal["<=", ">="]
    limit: Percent
    meets_limit: bool | None
    numerator: Count | None = None
    denominator: Count | None = None

    @model_validator(mode="after")
    def check_rate(self) -> Self:
        if ("numerator" in self.model_fields_set) != ("denominator" in self.model_fields_set):
            raise ValueError("include both secondary counts")
        if self.status in {"pending", "unavailable", "partial_window"}:
            if self.meets_limit is not None:
                raise ValueError("incomplete secondary cannot establish a pass or fail")
        else:
            if "numerator" in self.model_fields_set:
                if not self.denominator or self.numerator is None or self.numerator > self.denominator:
                    raise ValueError("invalid reviewed counts")
                rate = Decimal(100) * self.numerator / self.denominator
                if abs(rate - Decimal(str(self.value))) > Decimal("0.005"):
                    raise ValueError("rate differs from counts")
            else:
                rate = Decimal(str(self.value))
            limit = Decimal(str(self.limit))
            passes = rate <= limit if self.operator == "<=" else rate >= limit
            if passes != self.meets_limit:
                raise ValueError("inconsistent secondary limit result")
        return self


class Decision(Placement):
    spend_usd: Money | None = None
    qualifying_outcomes: Count | None = None
    primary: Primary
    secondary: Secondary


class Creative(Record):
    ad_variant_id: Text | None
    element: Text
    proposed_change: Text
    reference: Text | None = None
    reason: Text | None = None
    source_id: Text | None = None


class Comparison(Record):
    arms: Annotated[list[Text], Field(min_length=2)]
    varied: Annotated[list[Text], Field(min_length=1)]
    held_fixed: Annotated[list[Text], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_arms(self) -> Self:
        if len(set(self.arms)) != len(self.arms):
            raise ValueError("duplicate arm")
        return self


class Analyzed(Comparison):
    status: Literal["analyzed"]
    comparison_id: Text
    finding: Text


class Proposed(Comparison):
    status: Literal["proposed"]
    comparison_id: None
    decision_rule: Text
    estimated_cost_usd: Money | None = None
    available_for_test_usd: Money | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @model_validator(mode="after")
    def check_feasibility(self) -> Self:
        costs = {"estimated_cost_usd", "available_for_test_usd", "fits_budget"}
        if costs & self.model_fields_set:
            if any(getattr(self, k) is None for k in costs):
                raise ValueError("test cost, available balance and fits_budget required together")
            if self.fits_budget != (self.estimated_cost_usd <= self.available_for_test_usd):
                raise ValueError("incorrect fits_budget")
        if "fits_deadline" in self.model_fields_set and self.fits_deadline is None:
            raise ValueError("deadline result must be boolean")
        return self


class Evidence(Record):
    source_id: Text
    detail: Text


class Plan(Record):
    case_id: Text
    allocations_json: list[Allocation]
    unallocated_budget_usd: Money
    decision_metrics_json: list[Decision]
    creative_recommendations_json: list[Creative]
    comparisons_json: list[Annotated[Analyzed | Proposed, Field(discriminator="status")]]
    evidence_refs_json: list[Evidence]
    rationale: Text

    @model_validator(mode="after")
    def check_keys(self) -> Self:
        for records in (self.allocations_json, self.decision_metrics_json):
            if len({r.key for r in records}) != len(records):
                raise ValueError("duplicate scope and variant")
        if "\n" in self.rationale or "\r" in self.rationale:
            raise ValueError("rationale must be one line")
        return self

    def csv_row(self):
        row = self.model_dump(exclude_unset=True)
        for key in JSON_COLUMNS:
            row[key] = json.dumps(row[key], ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return row


HEADER = tuple(Plan.model_fields)
JSON_COLUMNS = [k for k in HEADER if k.endswith("_json")]


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def validate_row(row: dict) -> Plan:
    if tuple(row) != HEADER:
        raise ValueError(f"expected columns {HEADER}, got {tuple(row)}")
    data = row.copy()
    for key in JSON_COLUMNS:
        cell = data[key]
        if not isinstance(cell, str) or "\n" in cell or "\r" in cell:
            raise ValueError(f"{key}: expected single-line JSON")
        data[key] = json.loads(cell, object_pairs_hook=_unique)
        if re.search(r'\s', re.sub(r'"(?:\\.|[^"\\])*"', '""', cell)):
            raise ValueError(f"{key}: use compact JSON")
    money = data["unallocated_budget_usd"]
    if not isinstance(money, str) or not re.fullmatch(r"\d+(?:\.\d{1,2})?", money):
        raise ValueError("invalid unallocated_budget_usd")
    data["unallocated_budget_usd"] = float(money)
    return Plan.model_validate(data)


def validate_csv(path, expected_ids):
    path = Path(path)
    if b"\r" in path.read_bytes():
        raise ValueError("CSV needs LF line endings")
    plans = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError("incorrect CSV header")
        for row in reader:
            try:
                plan = validate_row(row)
                if plan.case_id in plans:
                    raise ValueError("duplicate case_id")
                plans[plan.case_id] = plan
            except ValueError as exc:
                raise ValueError(f"line {reader.line_num} ({row.get('case_id')}): {exc}") from exc
    expected = set(expected_ids)
    if expected != plans.keys():
        raise ValueError(f"case coverage differs: {expected ^ plans.keys()}")
    return plans
