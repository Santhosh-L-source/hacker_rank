"""Run the campaign planner. Partial and sample runs never publish submission output."""
import argparse
import asyncio
import csv
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from agent import compact, overview, run_case
from llm import DEFAULTS, LLM
from schema import HEADER, Plan, validate_csv
from tools.dossier import DATA, get_case_dossier

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
TRACES = CODE / "traces"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _manifest(ids, sample, source):
    paths = sorted(CODE.glob("*.py")) + sorted((CODE / "tools").glob("*.py"))
    paths += sorted(DATA.glob("*.sqlite")) + sorted((DATA / "campaign_briefs").glob("*.md"))
    paths += sorted((DATA / "media").rglob("*.*"))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(CODE.parent).as_posix().encode())
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return dict(ids=ids, sample=sample, fingerprint=digest.hexdigest(),
                request_sha256=_digest(source.read_bytes()),
                provider=os.getenv("LLM_PROVIDER", "groq"),
                endpoint_hash=_digest(os.getenv("LLM_BASE_URL", "").encode()),
                models={k: os.getenv(k, default) for k, default in DEFAULTS.items()})


def _checkpoint(path, case_id):
    if not path.exists():
        return None
    with path.open("rb") as f:
        last = None
        for line in f:
            if line.strip():
                last = line
    if last is None or not last.endswith(b"\n"):
        return None
    try:
        event = json.loads(last)
        if (event["event"] == "complete" and event["case_id"] == case_id
                and _digest(compact(event["plan"]).encode()) == event["sha256"]):
            plan = Plan.model_validate(event["plan"])
            if plan.case_id == case_id:
                return plan
    except (ValueError, KeyError, TypeError):
        pass
    return None


def _execute(request, client, directory):
    cid = request["case_id"]
    path = directory / f"{cid}.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        if stream.tell():
            stream.write("\n")  # separate a prior, interrupted final line
        def emit(event, **payload):
            row = dict(event=event, case_id=cid, time=datetime.now(timezone.utc).isoformat(), **payload)
            stream.write(compact(row) + "\n")
            stream.flush()

        try:
            plan = run_case(cid, client, emit, cache_dir=ROOT / ".cache" / "creative", request=request)
            data = plan.model_dump(exclude_unset=True)
            emit("complete", plan=data, sha256=_digest(compact(data).encode()))
            return plan
        except Exception as exc:
            emit("failed", error=type(exc).__name__)
            raise


def _publish(path, ids, plans):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with staging.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=HEADER, lineterminator="\n")
            writer.writeheader()
            for cid in ids:
                writer.writerow(plans[cid].csv_row())
        validate_csv(staging, ids)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def read_requests(source, sample=False):
    canonical = DATA / ("sample_marketing_requests.csv" if sample else "marketing_requests.csv")
    with canonical.open(encoding="utf-8-sig", newline="") as stream:
        expected = csv.DictReader(stream)
        campaigns = {r["case_id"]: r["campaign_id"] for r in expected}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != expected.fieldnames:
            raise ValueError("request columns do not match the release")
        result = {}
        for row in rows:
            cid = row["case_id"]
            if None in row or None in row.values() or not row["question"].strip():
                raise ValueError(f"malformed request {cid}")
            if cid in result or cid not in campaigns or campaigns[cid] != row["campaign_id"]:
                raise ValueError(f"invalid, duplicate or mismatched request {cid}")
            result[cid] = row
    if result.keys() != campaigns.keys():
        raise ValueError("request file must contain the complete expected ID set. Use --limit for a subset")
    return result


def check_input(rows):
    campaigns, deliveries, comparisons, segments = set(), set(), set(), set()
    for cid, row in rows.items():
        d = get_case_dossier(cid, request=row)
        if not d.brief or not d.performance() or not d.scopes:
            raise ValueError(f"{cid}: missing dossier evidence")
        compact(overview(d))
        campaigns.add(row["campaign_id"])
        deliveries.update(t["delivery_id"] for t in d.deliveries)
        comparisons.update(t["comparison_id"] for t in d.tests)
        segments.update(t["segment_report_id"] for t in d.segments)
    print(f"Input OK: {len(rows)} requests, {len(campaigns)} campaigns, {len(deliveries)} deliveries, "
          f"{len(comparisons)} comparisons, {len(segments)} segments. No inference performed.")


async def run(args):
    source = args.requests or DATA / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    rows = read_requests(source, args.sample)
    ids = list(rows)
    if args.limit is not None:
        if not 1 <= args.limit <= len(ids):
            raise ValueError("limit outside the available request range")
        ids = ids[:args.limit]
    if args.check_input:
        return check_input({cid: rows[cid] for cid in ids})
    if args.concurrency < 1 or not 1 <= args.batch_size <= 6:
        raise ValueError("concurrency must be positive and batch size between 1 and 6")
    full = not args.sample and args.limit is None
    if full and len(ids) != 500:
        raise ValueError("expected exactly 500 scored requests")
    name = args.run_name or ("scored" if full else "smoke")
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("run name must contain letters, digits, hyphens or underscores")
    directory = TRACES / name
    output = ROOT / "output.csv" if full else directory / "plans.csv"
    manifest = _manifest(ids, args.sample, source)
    manifest["full"] = full
    manifest["batch_size"] = args.batch_size
    if args.replay_sample:
        if not args.sample or args.batch_size < 2 or args.resume or not args.replay_sample.replace("-", "_").isidentifier():
            raise ValueError("replay requires a new sample batch run and a valid source name")
        prior = TRACES / args.replay_sample
        old = json.loads((prior / "run.json").read_text(encoding="utf-8"))
        if any(old[k] != v for k, v in manifest.items() if k != "fingerprint"):
            raise ValueError("replay requires matching source, selected cases and model settings")
    config = directory / "run.json"
    if args.resume:
        previous = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
        prior_ids = previous.get("ids", [])
        if (args.sample and 0 < len(prior_ids) < len(ids) and prior_ids == ids[:len(prior_ids)]
                and previous == dict(manifest, ids=prior_ids)
                and all(_checkpoint(directory / f"{cid}.jsonl", cid) for cid in prior_ids)):
            # Extend a completed sample smoke in the same run. Keep its real traces and billing.
            validate_csv(output, prior_ids)
            original = directory / f"sample-prefix-{len(prior_ids)}"
            original.mkdir(exist_ok=True)
            for filename in ("run.json", "plans.csv", "evaluation.md", "usage_report.md"):
                if (directory / filename).is_file():
                    (original / filename).write_bytes((directory / filename).read_bytes())
            stage = config.with_suffix(".tmp")
            stage.write_text(compact(manifest) + "\n", encoding="utf-8", newline="\n")
            stage.replace(config)
        elif previous != manifest:
            raise ValueError("cannot resume a missing or changed run. Choose a new --run-name")
    else:
        if directory.exists():
            raise ValueError("run already exists. Use --resume or a new --run-name")
        directory.mkdir(parents=True)
        config.write_text(compact(manifest) + "\n", encoding="utf-8", newline="\n")
    completed = {}
    if args.resume:
        for cid in ids:
            plan = _checkpoint(directory / f"{cid}.jsonl", cid)
            if plan is not None:
                completed[cid] = plan
    pending = [cid for cid in ids if cid not in completed]
    if pending:
        if args.replay_sample:
            client = SimpleNamespace(provider=manifest["provider"], ledger=directory / "usage.jsonl")
        else:
            client = LLM(directory / "usage.jsonl", concurrency=args.concurrency)
        if args.batch_size > 1:
            from batch import BatchClient
            client = BatchClient(client, args.batch_size)
            if args.replay_sample:
                client.replay_from(prior)
                (directory / "replay.json").write_text(compact(dict(source=args.replay_sample,
                    source_fingerprint=old["fingerprint"], ids=ids)), encoding="utf-8")
        slots = asyncio.Semaphore(args.concurrency * args.batch_size)

        async def worker(cid):
            async with slots:
                try:
                    completed[cid] = await asyncio.to_thread(_execute, rows[cid], client, directory)
                except Exception as exc:
                    # Provider exceptions may contain URLs. Never put request bodies or credentials in logs.
                    error = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else type(exc).__name__
                    print(f"{cid} failed: {error[:400]}", file=sys.stderr)
                else:
                    print(f"{cid} complete ({len(completed)}/{len(ids)})", flush=True)

        await asyncio.gather(*(worker(cid) for cid in pending))
    if len(completed) != len(ids):
        raise RuntimeError(f"{len(ids) - len(completed)} cases failed. No CSV published. Retry with --resume")
    _publish(output, ids, completed)
    print(f"{len(ids)} validated plans, {len(ids) - len(pending)} resumed. {output}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="read sample requests, never sample answers")
    parser.add_argument("--requests", type=Path, help="path to the supplied request CSV")
    parser.add_argument("--check-input", action="store_true", help="verify all dossiers without API calls")
    parser.add_argument("--limit", type=int, help="process the first N cases in input order")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1, help="group same-role decisions per model request")
    parser.add_argument("--replay-sample", help="reuse a previous sample run's exact model responses")
    parser.add_argument("--run-name", help="subdirectory under code/traces")
    parser.add_argument("--resume", action="store_true", help="reuse matching completed checkpoints")
    return asyncio.run(run(parser.parse_args(argv)))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
