# Campaign budget agent

Python 3.11+ on Windows. Run from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code\requirements.txt
.\.venv\Scripts\python.exe -m pytest -q code\tests
.\.venv\Scripts\python.exe -m pytest -q code\tests\test_contract.py -k test_gold
```

The checks load sample plans for validation only. The Windows checkout may use CRLF in input files. The suite validates the raw gold rows and tests the LF output contract in a temporary directory. The 82 non-default requests exercise arithmetic against the supplied SQLite snapshots. Mocked model responses verify retries, cache accounting, frame extraction and combined carousel input. No key or network access is needed for the checks after installation.

## Verify the input

The default inputs live in the release's dataset directory. To use the downloaded scored CSV, set its path explicitly. Run the following in an activated environment from the repository root.

~~~powershell
$requests = Join-Path $HOME 'Downloads\marketing_requests.csv'
python code/main.py --requests $requests --check-input
~~~

This checks columns, ID coverage, campaign associations and cutoff-filtered retrieval for every request without a model call. The supplied rows drive both planner and auditor. Keep the exact input file for resume and evaluation. The manifest records its SHA-256 hash, including line endings.

## Live runs

Set a provider key as described below. The following smoke run processes three sample requests, including video and A/B evidence. It never reads the worked plans. It incurs API charges.

```powershell
python code/main.py --sample --limit 3 --concurrency 2 --run-name smoke
```

Outputs go to `code/traces/smoke/`. Each case has its own JSONL file containing retrieved evidence, model tool calls, observed tool results, validation diagnostics, audit and final checkpoint. `usage.jsonl` holds per-call billing events. `plans.csv` is the partial output. Add `--resume` to the same command to retry failed or interrupted cases. Completed cases are reused only when inputs, code and model configuration match. Use a new run name for another independent trial. Run one process at a time per run name.

For a three-request trial with the downloaded file and a separate validation run on the 37 worked requests, use the following commands. Live runs send campaign evidence and any requested creative inputs to your chosen API and may incur charges.

~~~powershell
python code/main.py --requests $requests --limit 3 --run-name trial --concurrency 2
python code/evaluation/main.py --requests $requests --run-name trial
python code/main.py --sample --run-name samples
python code/evaluation/main.py --run-name samples
~~~

After reviewing the trial and samples, generate and evaluate all 500 scored plans.

~~~powershell
python code/main.py --requests $requests
python code/evaluation/main.py --requests $requests --judge
~~~

The full run publishes output.csv at the repository root after every plan passes submission validation. Scored traces default to code/traces/scored/. Exclude smoke or unrelated runs when packaging.

The planner receives a cutoff-filtered dossier, then uses native tool calls to choose which deliveries, comparisons, videos and images to inspect. It supplies purchases and client-facing explanations. Arithmetic and citations are recomputed before acceptance. A rejected turn permits up to three repairs. Repaired cases, net or volume objectives, audit floors, A/B attribution and visual checks trigger a blind auditor with a fresh dossier. A spending disagreement gets one reconciliation attempt. Unresolved decisions retain only mutually supported, valid spend.

## Evaluator

The evaluator checks CSV coverage, retrieves fresh cutoff evidence, compares tool results and the final checkpoint, and recalculates spending, settlement, secondary constraints and supported primary metrics. It checks explicit benchmarks, creative inspections, comparison arms and test proposals. The optional --judge flag calls FAST_MODEL to assess qualitative claims and alternatives, with charges in a separate judge_usage.jsonl. Omit that flag for offline replay. A REVIEW verdict produces a nonzero exit status. Investigate the cited trace, change the implementation and regenerate the run.

The scored reports go to code/evaluation/evaluation.md and code/evaluation/usage_report.md. Short and sample runs keep reports beside their traces. The sample evaluator scores exact allocations and metrics separately for the ten lowest SHA-256 case hashes and the other 27 examples. Only the evaluator and tests open worked answers. Mocked tests establish orchestration and arithmetic. They cannot measure live allocation accuracy.

## OpenRouter sample run

Use the process environment for OPENROUTER_API_KEY. In a fresh PowerShell environment with the dependencies installed, these commands start a new run and check the first three decisions before expanding coverage.

~~~powershell
$env:LLM_PROVIDER = "openrouter"
$env:PRIMARY_MODEL = "meta/muse-ember-1.1:free"
$env:FAST_MODEL = "google/gemma-4-26b-a4b-it:free"
$env:AUDITOR_MODEL = "nvidia/nemotron-3.5-super-vl:free"
$env:VLM_MODEL = "nvidia/nemotron-3.5-super-vl:free"
python code/main.py --sample --limit 3 --run-name validate --batch-size 6 --concurrency 1
python code/evaluation/main.py --run-name validate
~~~

After checking the three traces and worked answers, extend the completed run.

~~~powershell
python code/main.py --sample --run-name validate --batch-size 6 --concurrency 2 --resume
python code/evaluation/main.py --run-name validate
~~~

For the full dataset use the same provider configuration and the following commands.

~~~powershell
python code/main.py --requests .\dataset\marketing_requests.csv --run-name scored --batch-size 6 --concurrency 2
python code/evaluation/main.py --run-name scored
~~~

The grouped mode uses a JSON tool protocol. Each case has a cutoff dossier, including comparison records and required visual observations. The model can request more inspections. It selects an ordered set of eligible bids or specifies exact prices. The calculator fills only selected bids subject to the ad, scope, shared and budget ceilings. The agent validates the result, supports repairs and audits flagged decisions in a separate model context. Prompts for simultaneous cases can share a request. The batch archive preserves the model's actual choices. A batch is billed once and its case_ids field gives coverage. API concurrency is independent of batch size. Available routes can change, so check the resolved model recorded in the ledger.

For an offline check of a change in validation, --replay-sample accepts the name of a sample run with saved model responses. It checks each case's inputs, role, instructions and model settings and requires matching cached creative observations. It records provenance in replay.json and carries forward the original API usage. Preserve the original trace directories for latency reporting. The evaluator checks batch decisions against the corresponding saved model response. Exact comparison matches include all text. The creative reference check compares variant, literal reference and source ID. Empty lists are reported separately from the nonempty subset.

## Boundaries

Call tools.get_case_dossier(case_id) first. It reads the request, campaign brief, applicable revisions, ad catalog, scoped deliveries, outcome and secondary snapshots, test arms and video segments. Use dossier.performance() for a drill-down and dossier.cite(source_id, detail) to bind a note to a retrieved ID. The request cutoff can be moved earlier only. A/B records include assignment and held-fixed descriptions. Only concurrent comparable arms with one isolated change can justify crediting that change. A proposal uses a null comparison ID. Pass a test-result deadline to submit_plan only if the question specifies one. The booking deadline alone is insufficient.

Use schema.validate_row for a CSV row and tools.submit_plan for the parsed object and its dossier. Rejections are ValueError exceptions with repair diagnostics. Render accepted results using Plan.csv_row() and csv.DictWriter with schema.HEADER, UTF-8 and LF. The target rationale is one or two short sentences giving decision, exclusion and numeric switching condition. Use schema.validate_csv(path, expected_ids) to check the finished file. SQL cutoffs, arithmetic and guardrails are deterministic. Model language, retries, cache hits and media interpretation can vary.

## Model adapter

Set `LLM_PROVIDER` to `groq` (default), `openai`, `anthropic`, `gemini` or `openrouter`. Use the selected service's `GROQ_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or `OPENROUTER_API_KEY`. An explicit `LLM_API_KEY` overrides these and is required for a custom HTTPS root in `LLM_BASE_URL`. Never commit credentials.

Groq uses openai/gpt-oss-120b for planning and auditing, openai/gpt-oss-20b for fast calls and qwen/qwen3.8-27b for vision. The ledger uses the configured Groq token prices with a 50% discount on cached input. Vision splits slides or frames into groups of at most three for this model.

The OpenAI defaults use [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) for PRIMARY_MODEL and VLM_MODEL, [GPT-5.4 nano](https://developers.openai.com/api/docs/models/gpt-5.4-nano) for FAST_MODEL and [GPT-5.4](https://developers.openai.com/api/docs/models/gpt-5.4) for AUDITOR_MODEL. The fast default is deprecated. Override each role with a model available to your account. Other providers require an explicit model name for each role used.

Call `LLM(ledger_path).complete(case_id, role, system, prompt, prefix=brief)`. Supply the variable name as role, for example `PRIMARY_MODEL`. Stable instructions, tool schemas and shared briefs precede case text for [automatic prefix reuse](https://developers.openai.com/api/docs/guides/prompt-caching). [Anthropic Messages](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) and [OpenRouter Claude](https://openrouter.ai/docs/guides/best-practices/prompt-caching) use explicit cache breakpoints. [Gemini](https://ai.google.dev/gemini-api/docs/openai) uses its Chat Completions endpoint. Cache hits depend on the provider.

Keep one JSONL ledger per run. Provider usage.cost takes precedence. Otherwise configure `LLM_PRICES_JSON` as a JSON mapping of model names to USD rates per million tokens in uncached input, cached input, output and optional cache write order. For example, `{"my-model":[2,0.5,8,2.5]}` illustrates the format. The fourth rate is required when the provider reports writes. Calls with missing billing information raise an error and log the failed attempt. Built-in estimates cover the listed Groq and OpenAI models.

