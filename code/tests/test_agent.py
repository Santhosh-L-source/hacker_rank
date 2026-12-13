"""End-to-end tests replace the network boundary only. No credentials or paid calls."""
import csv
import json
from collections import Counter
from types import SimpleNamespace

import pytest

import agent
import main
from evaluation.main import evaluate, live_timing, metrics_match
from schema import validate_csv, validate_row
from tools import get_case_dossier
from tools.dossier import DATA
from tools.planning import Proposal, materialize


def test_replay_timing_preserves_original_retries_and_overlap(tmp_path):
    live, replay = tmp_path / "live", tmp_path / "replay"
    live.mkdir()
    replay.mkdir()
    (replay / "replay.json").write_text(json.dumps(dict(source="live", ids=["first"])))

    def write(path, intervals):
        rows = []
        for a, b in intervals:
            rows.append(dict(name="get_case_dossier", time=f"2026-01-01T00:00:{a:02d}"))
            rows.append(dict(event="end", time=f"2026-01-01T00:00:{b:02d}"))
        path.write_text("\n".join(map(json.dumps, rows)))

    write(live / "first.jsonl", [(0, 6), (20, 24)])
    write(replay / "first.jsonl", [(2, 3)])
    write(replay / "second.jsonl", [(3, 9)])
    assert live_timing(replay, ["first", "second"]) == (8, 8, 13)


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]


def call(name, args, index=0):
    return dict(id=f"tool-{index}", type="function",
                function=dict(name=name, arguments=json.dumps(args)))


def proposal(plan):
    return dict(allocations=[a.model_dump() for a in plan.allocations_json],
                creative_recommendations=[c.model_dump(exclude_unset=True)
                                              for c in plan.creative_recommendations_json],
                comparisons=[c.model_dump(exclude_unset=True) for c in plan.comparisons_json],
                evidence_refs=[], rationale=plan.rationale)


@pytest.fixture
def samples():
    with (DATA / "sample_output.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [validate_row(row) for row in csv.DictReader(stream)]


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "TRACES", tmp_path / "traces")
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "mock-key-only")
    monkeypatch.setenv("LLM_BASE_URL", "https://testing.invalid/v1")
    models = {"PRIMARY_MODEL": "planner", "AUDITOR_MODEL": "auditor", "VLM_MODEL": "vision"}
    for role, model in models.items():
        monkeypatch.setenv(role, model)
    monkeypatch.setenv("LLM_PRICES_JSON", json.dumps({m: [2, 1, 3] for m in models.values()}))
    monkeypatch.setattr("llm.requests.post", lambda *a, **k: pytest.fail("unmocked HTTP request"))
    return tmp_path


def response(message):
    body = dict(choices=[dict(message=message)], usage=dict(prompt_tokens=80, completion_tokens=20,
                prompt_tokens_details=dict(cached_tokens=30)))
    return SimpleNamespace(status_code=200, json=lambda: body)


def test_cli_smoke_drilldowns_blind_audit_cache_and_resume(isolated, samples, monkeypatch):
    first, second, third = samples[:3]
    examples = {p.case_id: p for p in samples[:3]}
    calls = Counter()

    def post(url, *, json, **kwargs):
        assert url == "https://testing.invalid/v1/chat/completions"
        model = json["model"]
        calls[model] += 1
        messages = json["messages"]
        if model == "vision":
            images = messages[-1]["content"]
            assert images[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
            obs = dict(label=images[1]["text"], detail="observed phone shot")
            return response(dict(content=agent.compact({"observations": [obs]})))
        assert json["tool_choice"] == "required"
        assert {s["function"]["name"] for s in json["tools"]} == set(agent.SPECS)
        info = agent.json.loads(messages[2]["content"][0]["text"])
        cid = info["request"]["case_id"]
        p = examples[cid]
        previous = [m for m in messages if m["role"] == "tool"]
        if model == "auditor" and not previous:
            assert p.rationale not in str(messages)
            assert "disagreement" not in info
        if not previous:
            batch = [call("get_delivery_details", {"delivery_id": info["deliveries"][0]["delivery_id"]}),
                     call("calculate", {}, 1)]
            if cid == first.case_id:
                batch.append(call("get_ab_test_and_video_metrics", {}, 2))
        elif cid == first.case_id and len(previous) == 3:
            assert "segments" in agent.json.loads(previous[-1]["content"])
            batch = [call("inspect_creative", dict(ad_variant_id=p.creative_recommendations_json[0].ad_variant_id), 3)]
        else:
            assert not any("error" in agent.json.loads(m["content"]) for m in previous)
            batch = [call("submit_plan", proposal(p), 4)]
        return response(dict(role="assistant", content=None, tool_calls=batch))

    monkeypatch.setattr("llm.requests.post", post)
    argv = ["--sample", "--limit", "3", "--concurrency", "2", "--run-name", "trial"]
    output = main.main(argv)
    assert output == isolated / "traces" / "trial" / "plans.csv"
    assert not (isolated / "output.csv").exists()
    got = validate_csv(output, examples.keys())
    assert list(got) == list(examples)
    for cid, p in examples.items():
        assert got[cid].allocations_json == p.allocations_json
        assert got[cid].comparisons_json == p.comparisons_json
        assert got[cid].creative_recommendations_json == p.creative_recommendations_json
        events = lines(output.parent / f"{cid}.jsonl")
        assert events[0]["name"] == "get_case_dossier"
        assert events[-1]["event"] == "complete"
        assert any(e["event"] == "audit" for e in events) == (cid != second.case_id)
        assert "mock-key-only" not in str(events) and "base64," not in str(events)
    assert calls["vision"] == 1  # Auditor shares the disk cache, never the planner's proposal.
    usage = lines(output.parent / "usage.jsonl")
    assert len(usage) == sum(calls.values())
    assert all(x["ok"] and x["total_tokens"] == 100 and x["cost_usd"] for x in usage)
    assert {x["case_id"] for x in usage} == set(examples)
    before = output.read_bytes()
    source = DATA / "sample_marketing_requests.csv"
    assert evaluate(output.parent, source, output, output.parent) == 0
    summary = (output.parent / "evaluation.md").read_text(encoding="utf-8")
    assert "3/3 cases passed" in summary
    assert all(f"| {cid} | PASS |" in summary for cid in examples)
    cost = (output.parent / "usage_report.md").read_text(encoding="utf-8")
    assert f"{100 * len(usage):,} tokens in total" in cost
    assert "planner" in cost and "auditor" in cost and "vision" in cost
    def judge(cid, role, rubric, prompt):
        body = json.loads(prompt)
        assert role == "FAST_MODEL" and "unsettled" in rubric
        assert body["request"]["case_id"] == cid and body["deliveries"] and body["evidence"]
        return {"defects": ["unsupported comparison"] if cid == first.case_id else []}
    assert evaluate(output.parent, source, output, output.parent, SimpleNamespace(complete=judge)) == 1
    assert "judge: unsupported comparison" in (output.parent / "evaluation.md").read_text(encoding="utf-8")
    # Prove that trace tampering and skipped comparisons cannot earn a clean verdict.
    trace = output.parent / f"{first.case_id}.jsonl"
    original = trace.read_bytes()
    altered = lines(trace)
    altered[0]["result"]["brief"] = ""
    trace.write_text("\n".join(json.dumps(row) for row in altered
                               if row.get("name") != "get_ab_test_and_video_metrics"), encoding="utf-8")
    assert evaluate(output.parent, source, output, output.parent) == 1
    report = (output.parent / "evaluation.md").read_text(encoding="utf-8")
    assert "differs from cutoff evidence" in report and "assignment record was never opened" in report
    trace.write_bytes(original)
    monkeypatch.setattr("llm.requests.post", lambda *a, **k: pytest.fail("replayed complete checkpoint"))
    assert main.main(argv + ["--resume"]).read_bytes() == before
    with pytest.raises(ValueError, match="changed run"):
        main.main(["--sample", "--limit", "2", "--run-name", "trial", "--resume"])


def test_failed_checkpoint_then_resume_only_failure(isolated, samples, monkeypatch):
    examples = {p.case_id: p for p in samples[:2]}
    seen = Counter()
    first, second = examples

    def post(url, *, json, **kwargs):
        info = agent.json.loads(json["messages"][2]["content"][0]["text"])
        cid = info["request"]["case_id"]
        seen[cid] += 1
        if cid == first:
            return SimpleNamespace(status_code=400)
        return response(dict(content=None, tool_calls=[call("submit_plan", proposal(examples[cid]))]))

    monkeypatch.setattr("llm.requests.post", post)
    argv = ["--sample", "--limit", "2"]
    with pytest.raises(RuntimeError, match="1 cases failed"):
        main.main(argv)
    directory = isolated / "traces" / "smoke"
    assert not (directory / "plans.csv").exists()
    assert lines(directory / f"{first}.jsonl")[-1]["event"] == "failed"
    assert lines(directory / f"{second}.jsonl")[-1]["event"] == "complete"

    def retry(url, *, json, **kwargs):
        messages = json["messages"]
        if json["model"] == "vision":
            label = messages[-1]["content"][1]["text"]
            return response(dict(content=agent.compact({"observations": [dict(label=label, detail="phone")]})))
        cid = agent.json.loads(messages[2]["content"][0]["text"])["request"]["case_id"]
        assert cid == first
        seen[cid] += 1
        if len(messages) == 3:
            return response(dict(content=None, tool_calls=[call("get_ab_test_and_video_metrics", {})]))
        data = proposal(examples[cid])
        if len(messages) == 5:
            ad = data["creative_recommendations"][0]["ad_variant_id"]
            return response(dict(content=None, tool_calls=[call("inspect_creative", dict(ad_variant_id=ad), 1)]))
        return response(dict(content=None, tool_calls=[call("submit_plan", data, 2)]))

    monkeypatch.setattr("llm.requests.post", retry)
    output = main.main(argv + ["--resume"])
    assert len(validate_csv(output, examples)) == 2 and seen[second] == 1


@pytest.mark.parametrize("repairable", [True, False])
def test_three_repairs_and_risk_trigger(samples, repairable):
    p = samples[1]
    responses = Counter()
    events = []

    def complete(cid, role, system, prompt, **kwargs):
        responses[role] += 1
        data = proposal(p)
        if role == "PRIMARY_MODEL" and (responses[role] <= 3 or not repairable):
            data["allocations"][0]["allocation_usd"] = 999999
        if role == "AUDITOR_MODEL":
            assert not kwargs["history"] and p.rationale not in prompt
        return dict(tool_calls=[call("submit_plan", data, responses[role])])

    args = (p.case_id, SimpleNamespace(complete=complete), lambda event, **kw: events.append((event, kw)))
    if repairable:
        assert agent.run_case(*args).allocations_json == p.allocations_json
        assert responses["AUDITOR_MODEL"] == 1
        assert ("risk", {"triggers": ["repair"]}) in events
    else:
        with pytest.raises(RuntimeError, match="repair limit"):
            agent.run_case(*args)
    assert responses["PRIMARY_MODEL"] == 4
    assert sum(event == "repair" for event, _ in events) == 3


def test_audit_disagreement_gets_one_reconciliation_then_intersection(samples):
    p = samples[2]
    events = []

    def complete(cid, role, system, prompt, **kwargs):
        data = proposal(p)
        if role == "AUDITOR_MODEL":
            data["allocations"] = []
            data["rationale"] = "Hold the whole budget until the delivery evidence is verified."
        return {"tool_calls": [call("submit_plan", data)]}

    result = agent.run_case(p.case_id, SimpleNamespace(complete=complete),
                            lambda e, **kw: events.append((e, kw)))
    assert not result.allocations_json
    assert result.unallocated_budget_usd == float(get_case_dossier(p.case_id).request["budget_usd"])
    assert [v["stage"] for e, v in events if e == "model"] == ["planner", "auditor", "reconcile"]
    assert any(e == "audit" and not v["agreement"] for e, v in events)


def test_no_other_risk_escalations(samples):
    p = samples[1]
    d = get_case_dossier(p.case_id)
    assert agent._risks(d, p, 0) == []
    d.request["secondary_operator"] = ">="
    assert agent._risks(d, p, 0) == ["audit_floor"]
    d.request["secondary_operator"] = "<="
    d.request["objective"] = "net_value"
    assert agent._risks(d, p, 0) == ["net_value"]


def test_all_worked_allocations_materialize_from_raw_data(samples):
    for p in samples:
        d = get_case_dossier(p.case_id)
        payload = proposal(p)
        payload["evidence_refs"] = [e.model_dump() for e in p.evidence_refs_json]
        built = materialize(d, Proposal.model_validate(payload))
        assert built.allocations_json == p.allocations_json
        assert built.unallocated_budget_usd == p.unallocated_budget_usd
        assert metrics_match(built, p)


def test_external_requests_drive_planner_and_auditor(isolated, monkeypatch, samples):
    external = isolated / "marketing_requests.csv"
    records = list(main.read_requests(DATA / "sample_marketing_requests.csv", sample=True).values())
    first = records[0]
    first["question"] = "Use this alternate brief for the current decision."
    first["objective"] = "max_confirmed_outcomes"
    with external.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    seen = []
    def post(url, *, json, **kwargs):
        info = agent.json.loads(json["messages"][2]["content"][0]["text"])
        assert info["request"] == first
        seen.append(json["model"])
        data = dict(allocations=[], creative_recommendations=[], comparisons=[], evidence_refs=[],
                    rationale="Hold the budget pending final confirmation.")
        return response(dict(content=None, tool_calls=[call("submit_plan", data)]))
    monkeypatch.setattr("llm.requests.post", post)
    args = ["--sample", "--requests", str(external), "--limit", "1"]
    assert main.main(args + ["--check-input"]) is None
    assert not seen
    path = main.main(args)
    assert seen == ["planner", "auditor"]
    assert validate_csv(path, [first["case_id"]])
    external.write_bytes(external.read_bytes().replace(b"alternate", b"modified"))
    with pytest.raises(ValueError, match="changed run"):
        main.main(args + ["--resume"])


def test_missing_benchmark_and_placement_inspection_are_repairable(samples):
    p = samples[1]
    d = get_case_dossier(p.case_id)
    args = Proposal.model_validate(proposal(p))
    ref = d.deliveries[0]["delivery_id"]
    d.request["question"] = f"Use {ref} as the reference extract."
    with pytest.raises(ValueError, match="open benchmark"):
        agent._check_evidence(d, args, set())
    with pytest.raises(ValueError, match="cite each named"):
        agent._check_evidence(d, args, {ref})
    args = Proposal.model_validate(dict(proposal(p), evidence_refs=[d.cite(ref, "Different audience.")]))
    agent._check_evidence(d, args, {ref})
    d.request["question"] = "Check the placement review."
    with pytest.raises(ValueError, match="inspect_creative"):
        agent._check_evidence(d, args, set())
    for a in args.allocations:
        d.inspections[a.ad_variant_id] = {"vision": {}, "required_detail": "check clearance"}
    agent._check_evidence(d, args, set())


def test_completed_comparison_needs_inspection_of_both_arms(samples):
    p = next(p for p in samples if any(c.status == "analyzed" for c in p.comparisons_json))
    d = get_case_dossier(p.case_id)
    d.request["question"] = "Report both completed arms and propose one follow-up test."
    args = Proposal.model_validate(proposal(p))
    opened = {t["comparison_id"] for t in d.tests}
    with pytest.raises(ValueError, match="comparison and rollout"):
        agent._check_evidence(d, args, opened)
    with pytest.raises(ValueError, match="follow-up"):
        agent._check_evidence(d, args.model_copy(update={"comparisons": []}), opened)


def test_priced_experiment_rejects_missing_one_time_fee(samples):
    p = next(p for p in samples if any(getattr(c, "fits_budget", None) is not None for c in p.comparisons_json))
    d = get_case_dossier(p.case_id)
    d.request["question"] += " Plus a one-time $7 setup fee."
    with pytest.raises(ValueError, match="test minimum"):
        materialize(d, Proposal.model_validate(proposal(p)))


def test_batch_bid_order_and_caps():
    from batch import fill
    data = dict(request={"budget_usd": "140"}, shared_cap_usd=60, shared_ads=["a", "b"],
                scopes=[dict(scope_id="east", max_spend_usd=80), dict(scope_id="west", max_spend_usd=90)],
                candidates={k: dict(scope_id=s, ad_variant_id=a, ceiling_usd=c)
                            for k, s, a, c in [("A", "east", "a", 33), ("B", "west", "b", 70),
                                               ("C", "east", "c", 80), ("D", "west", "d", 90)]})
    assert fill(["A", "B", "C", "D"], data) == {"A": 33, "B": 27, "C": 47, "D": 33}
    assert fill(["B", "A"], data) == {"B": 60}
    assert fill([], data) == {}
    with pytest.raises(KeyError):
        fill(["missing"], data)


def test_batch_ledger_counts_request_once(isolated, monkeypatch):
    from batch import BatchClient
    from concurrent.futures import ThreadPoolExecutor
    from llm import LLM
    from evaluation.main import usage_report
    from tools.planning import overview
    rows = list(main.read_requests(DATA / "sample_marketing_requests.csv", True).values())[1:3]
    ids = [r["case_id"] for r in rows]
    def post(url, *, json, **kwargs):
        cases = agent.json.loads(json["messages"][-1]["content"][0]["text"])
        assert cases.keys() == set(ids)
        replies = {cid: {"submit_plan": {"priority": ["P1"], "rationale": "Fund the first."}} for cid in cases}
        return response(dict(content=agent.compact({"cases": replies})))
    monkeypatch.setattr("llm.requests.post", post)
    ledger = isolated / "usage.jsonl"
    runner = BatchClient(LLM(ledger), 2)
    def request_one(cid):
        d = get_case_dossier(cid)
        ctx = dict(overview(d), extra_evidence={})
        result = runner.complete(cid, "PRIMARY_MODEL", agent.SYSTEM, agent.compact(ctx), prefix=d.brief,
                                 tools=agent.TOOLS)
        args = json.loads(result["tool_calls"][0]["function"]["arguments"])
        assert args["allocations"][0]["scope"]["scope_id"] in d.scopes
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(request_one, ids))
    assert len(lines(ledger)) == 1
    assert "100 tokens in total" in usage_report(ledger, ids)
    monkeypatch.setattr("llm.requests.post", lambda *a, **k: pytest.fail("unexpected paid call"))
    runner = BatchClient(LLM(isolated / "replayed" / "usage.jsonl"), 2)
    runner.replay_from(isolated)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(request_one, reversed(ids)))
    assert runner.client.ledger.read_bytes() == ledger.read_bytes()
    with pytest.raises(ValueError, match="replay input"):
        runner._request("PRIMARY_MODEL", agent.SYSTEM, [(ids[0], {"changed": True}, None)])


def test_extend_sample_prefix_without_replay(isolated, monkeypatch):
    seen = []
    def execute(cid, client, emit, **kwargs):
        seen.append(cid)
        return materialize(get_case_dossier(cid), Proposal(allocations=[], creative_recommendations=[],
                           comparisons=[], evidence_refs=[], rationale="Await confirmation."))
    monkeypatch.setattr(main, "run_case", execute)
    args = ["--sample", "--concurrency", "1", "--run-name", "prefix"]
    path = main.main(args + ["--limit", "1"])
    old = path.read_bytes()
    main.main(args + ["--limit", "2", "--resume"])
    assert len(seen) == len(set(seen)) == 2
    assert (path.parent / "sample-prefix-1" / "plans.csv").read_bytes() == old
    assert list(validate_csv(path, seen)) == seen


def test_empty_test_placeholder_and_unambiguous_variant():
    from batch import decode
    data = dict(request={"budget_usd": "25"}, shared_cap_usd=None, shared_ads=[],
                scopes=[dict(scope_id="east", max_spend_usd=25)],
                candidates={"P1": dict(scope_id="east", ad_variant_id="a", ceiling_usd=25)})
    args = {"priority": ["a"], "rationale": "Within limits.", "test": {"ad": "", "fixed": []}}
    calls = decode({"submit_plan": args}, data, "batch")
    plan = Proposal.model_validate_json(calls[0]["function"]["arguments"])
    assert plan.allocations[0].allocation_usd == 25
    assert not plan.comparisons


def test_batch_wrapper_recovery_respects_membership():
    from batch import case_answer
    sample = {"cases": {"first": {"priority": []}}, "second": {"priority": ["P1"]}}
    assert case_answer(sample, "second") == sample["second"]
    assert case_answer(sample, "missing") is None
    sample["cases"]["second"] = {"priority": []}
    with pytest.raises(ValueError, match="conflicting"):
        case_answer(sample, "second")
