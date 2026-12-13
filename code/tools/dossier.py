"""Case-bound read-only retrieval. All date cutoffs are applied before ranking."""
import csv
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "dataset"
TABLES = ("case_scopes", "ads", "ad_limits", "delivery_report", "outcome_reports",
          "secondary_reports", "video_segment_metrics", "ab_tests")


@lru_cache
def requests(dataset=DATA):
    cases = {}
    for name in ("marketing_requests", "sample_marketing_requests"):
        with (dataset / f"{name}.csv").open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                if row["case_id"] in cases:
                    raise ValueError("duplicate request ID")
                cases[row["case_id"]] = row
    return cases


@lru_cache
def _briefs(dataset):
    result = {}
    for path in (dataset / "campaign_briefs").glob("*.md"):
        text = path.read_text(encoding="utf-8")
        campaign = re.search(r"\bcampaign_\d+\b", text).group()
        if campaign in result:
            raise ValueError(f"duplicate brief for {campaign}")
        result[campaign] = text
    return result


def get_brief(campaign_id, dataset=DATA):
    return _briefs(dataset)[campaign_id]


def report_status(row, cutoff, *, delivery_date=None):
    if not row or row["reported_on"] > cutoff:
        return "unavailable"
    secondary = "numerator" in row
    if secondary and not row["denominator"]:
        return "unavailable"
    observed = row["numerator" if secondary else "count"]
    unsettled = (row.get("settles_on") or "") > cutoff
    if observed is None:
        return "pending" if unsettled else "unavailable"
    definition = (row.get("measurement_definition") or "").lower()
    if unsettled or "partial export" in definition or "partial window" in definition:
        return "partial_window"
    if secondary and delivery_date and row.get("window_days"):
        elapsed = date.fromisoformat(row["reported_on"]) - date.fromisoformat(delivery_date)
        if elapsed.days < row["window_days"]:
            return "partial_window"
    return "confirmed"


@dataclass
class Dossier:
    request: dict
    brief: str
    scopes: dict
    ads: dict
    limits: dict
    deliveries: list
    tests: list
    segments: list
    sources: dict = field(default_factory=dict)
    inspections: dict = field(default_factory=dict)
    dataset: Path = DATA

    def cite(self, source_id, detail):
        if source_id not in self.sources:
            raise ValueError(f"source not retrieved: {source_id}")
        return {"source_id": source_id, "detail": detail}

    def performance(self, *, ad_id=None, scope_id=None, include_references=False):
        return [d for d in self.deliveries if (include_references or not d["reference"])
                and (ad_id is None or d["ad_id"] == ad_id)
                and (scope_id is None or d["scope_id"] == scope_id)]

    def isolated_test(self, comparison_id):
        """Conservative design check. This does not establish statistical significance."""
        tests = [t for t in self.tests if t["comparison_id"] == comparison_id]
        deliveries = {d["delivery_id"]: d for d in self.performance()}
        arms = defaultdict(set)
        changes, scopes = set(), set()
        for t in tests:
            method = t["assignment_method"].lower()
            if not re.search(r"\bat random\b|\brandomized share\b|\bbefore randomization\b", method):
                return False
            d = deliveries.get(t["delivery_id"])
            if not d or any(not d[k] or d[k]["status"] != "confirmed" for k in ("outcome", "secondary")):
                return False
            scopes.add(d["scope_id"])
            arms[t["arm_id"]].add(d["delivery_date"])
            ad = self.ads[d["ad_id"]]
            changes.add((ad["ad_copy"], ad["cta"], ad["media_path"]))
        if len(arms) != 2 or len(scopes) != 1 or len(changes) != 2:
            return False
        if len(set(map(frozenset, arms.values()))) != 1:
            return False
        copy, cta, media = (set(field) for field in zip(*changes))
        # Replacing one asset with another may change several visual elements.
        if len(media) > 1 and all(media):
            return False
        return sum(len(field) > 1 for field in (copy, cta, media)) == 1

    def trace(self):
        return dict(request=self.request, brief=self.brief, scopes=list(self.scopes.values()),
                    ads=list(self.ads.values()), limits=list(self.limits.values()),
                    deliveries=self.deliveries, tests=self.tests, segments=self.segments,
                    inspections=self.inspections, source_ids=sorted(self.sources))


def _connect(dataset):
    conn = sqlite3.connect(":memory:", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        for table in TABLES:
            path = (dataset / f"{table}.sqlite").resolve()
            conn.execute(f"ATTACH ? AS {table}_db", (path.as_uri() + "?mode=ro",))
        conn.execute("PRAGMA query_only=ON")
        return conn
    except Exception:
        conn.close()
        raise


def get_case_dossier(case_id, *, dataset=DATA, as_of=None, request=None):
    dataset = Path(dataset)
    original = requests(dataset)[case_id]
    r = (original if request is None else request).copy()
    if r["case_id"] != case_id or r["campaign_id"] != original["campaign_id"]:
        raise ValueError("request does not match the supplied campaign archive")
    if date.fromisoformat(r["as_of"]) > date.fromisoformat(original["as_of"]):
        raise ValueError("cannot extend request cutoff")
    if as_of is not None:
        if date.fromisoformat(as_of) > date.fromisoformat(r["as_of"]):
            raise ValueError("cannot extend request cutoff")
        r["as_of"] = date.fromisoformat(as_of).isoformat()
    cutoff = r["as_of"]
    refs = sorted(set(re.findall(r"\bdelivery_\d+\b", r["question"])))
    with closing(_connect(dataset)) as conn:
        def rows(sql, *params):
            return [dict(row) for row in conn.execute(sql, params)]

        markers = ",".join("?" for _ in refs) or "NULL"
        ds = rows(f"""SELECT d.* FROM delivery_report d JOIN case_scopes s USING(scope_id)
                      JOIN ads a ON a.ad_id=d.ad_id
                      WHERE d.delivery_date <= ? AND (s.case_id = ? OR d.delivery_id IN ({markers})
                        OR (s.case_id IS NULL AND a.ad_source='peer' AND a.campaign_id=?
                            AND instr(lower(?), lower(a.brand)) > 0))
                      ORDER BY d.delivery_id""", cutoff, case_id, *refs, r["campaign_id"], r["question"])
        ids = [d["delivery_id"] for d in ds]
        placeholders = ",".join("?" for _ in ids) or "NULL"
        scopes = rows(f"""SELECT * FROM case_scopes WHERE case_id=?
                        OR scope_id IN (SELECT scope_id FROM delivery_report
                        WHERE delivery_id IN ({placeholders})) ORDER BY scope_id""", case_id, *ids)
        scopes = {s["scope_id"]: s for s in scopes}
        ads = rows(f"""SELECT * FROM ads WHERE campaign_id=?
                     OR ad_id IN (SELECT ad_id FROM delivery_report
                     WHERE delivery_id IN ({placeholders})) ORDER BY ad_id""", r["campaign_id"], *ids)
        ads = {a["ad_id"]: a for a in ads}
        limits = rows("""SELECT l.* FROM ad_limits l JOIN case_scopes s USING(scope_id)
                       WHERE s.case_id=? AND l.reported_on<=? AND l.effective_on<=?
                       ORDER BY l.effective_on,l.reported_on,l.limit_id""", case_id, cutoff, cutoff)
        limits = {(l["scope_id"], l["ad_id"]): l for l in limits}

        def reports(table):
            return rows(f"""SELECT * FROM {table} WHERE delivery_id IN ({placeholders})
                            AND reported_on <= ? ORDER BY reported_on,delivery_id""", *ids, cutoff)

        grouped = defaultdict(list)
        tests, segments = reports("ab_tests"), reports("video_segment_metrics")
        sources = {case_id: r, **scopes, **ads}
        for report in reports("outcome_reports") + reports("secondary_reports"):
            grouped[report["delivery_id"]].append(report)
            sources[report["report_id"]] = report

    for d in ds:
        d["reference"] = scopes[d["scope_id"]]["case_id"] != case_id
        d["reports"] = grouped[d["delivery_id"]]
        d["outcome"] = d["secondary"] = None
        for row in d["reports"]:
            row["status"] = report_status(row, cutoff, delivery_date=d["delivery_date"])
            if row.get("stage") == "outcome" and row["event"] == r["success_event"]:
                d["outcome"] = row
            if row.get("metric") == r["secondary_metric"]:
                d["secondary"] = row
        sources[d["delivery_id"]] = d
    for row in tests:
        sources.setdefault(row["comparison_id"], []).append(row)
    sources.update({s["segment_report_id"]: s for s in segments})
    sources.update({l["limit_id"]: l for l in limits.values()})
    brief = get_brief(r["campaign_id"], dataset)
    sources[r["campaign_id"]] = brief
    return Dossier(r, brief, scopes, ads, limits, ds, tests, segments, sources, dataset=dataset)
