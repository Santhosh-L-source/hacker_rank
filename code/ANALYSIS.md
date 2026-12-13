# Campaign budget audit

Audited release `44cc3a7`. AGENTS.md, README.md, problem_statement.md, SUBMISSION.md, agent_trace_instructions.md and dataset/output_json.md define the task. There is no separate evaluation_criteria.md, CLAUDE.md, scoring weight table or mandated model. All four Python and report starters were empty.

## Contract

Recommend eligible placements using the client's objective, exact outcome definition, secondary rule and evidence available at `as_of`. Explain unsupported spend and what changes the decision. Evaluate evidence retrieval, reasoning and decision for each case. The [statement](../problem_statement.md#required-output) encourages "deterministic verification, batching, caching, and token efficiency." Keep credentials external and kickoff data intact. Regenerate the file through the agent after any fix.

    case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale

Use the [field guide](../dataset/output_json.md). Write UTF-8, LF, compact arrays of objects. Use [] for empty, null for missing or pending and 0 for measured zero. Keep trace metadata private to the evaluator. Proposed test costs do not reduce the rollout remainder. Include fits_deadline only for a requested test-result deadline.

Upload 500 unique scored rows as output.csv. Place source, prompts, dependencies, README, scored traces, evaluation/evaluation.md and evaluation/usage_report.md at their required paths under the root of code.zip. Include log.txt and agent-trace.zip at the root of chat_transcript.zip. Each slot allows 50 MiB. Exclude secrets, installed packages, kickoff inputs, caches and nested archives from code.zip.

## Data under dataset/

SQLite column types are TEXT unless marked I for INTEGER or R for REAL. Asterisk denotes primary key components. Each file contains the table named by its stem.

|File|Rows|Columns|
|---|---:|---|
|case_scopes.sqlite|1239|scope_id*, case_id, country, region, audience, platform, channel, device, os, language, age_band, eligible I, max_spend_usd R|
|ads.sqlite|221|ad_id*, campaign_id, ad_copy, cta, media_path, ad_source, brand|
|delivery_report.sqlite|2155|delivery_id*, scope_id, delivery_date, impressions I, clicks I, interactions I, video_starts I, spend_usd R, ad_id|
|outcome_reports.sqlite|4571|report_id*, delivery_id, event, stage, count I, reported_on, settles_on, measurement_definition|
|secondary_reports.sqlite|2193|report_id*, delivery_id, metric, numerator I, denominator I, window_days I, reported_on, settles_on|
|ad_limits.sqlite|792|limit_id*, scope_id, ad_id, max_spend_usd R, remaining_capacity I, effective_on, reported_on, reason|
|ab_tests.sqlite|210|comparison_id*, arm_id*, delivery_id*, assignment_method, changed_element, held_fixed, reported_on|
|video_segment_metrics.sqlite|594|segment_report_id*, delivery_id, segment_start_ms I, segment_end_ms I, playbacks_at_start I, playbacks_at_end I, cta_clicks I, reported_on|

marketing_requests.csv (500) and sample_marketing_requests.csv (37 disjoint cases) share case_id*, campaign_id, question, as_of, decision_deadline, budget_usd R, objective, success_event, outcome_value_usd R, incentive_cost_usd R, secondary_metric, secondary_operator, secondary_limit_pct R. sample_output.csv contains 37 plans. output.csv is a header only.

- Map campaign_id to the ID inside each of 30 campaign_briefs/*.md files. Follow case_id to scopes, scope_id to deliveries and delivery_id to reports, segments and test arms. All eight database foreign-key checks found zero orphans. Catalog ad_id is output ad_variant_id. Of 221 ads, 207 belong to clients and 14 are peers. Get named peer records by campaign and brand or explicit delivery IDs (57 reference questions). Never fund them.
- 2,135 scope/ad pairs have one delivery and ten pairs have two. Aggregate once per delivery after choosing snapshots. The 98 comparisons can include multiple deliveries per arm. Inspect assignment, concurrency, overlap and actual changes before pooling or claiming causality.
- All 88 media paths exist. Six ads use newline-delimited carousels. Of 60 JPEGs, 22 measure 480x600. All 28 MP4s decoded, spanning 6 to 53.93 seconds at 360x360, 360x450, 360x640 or 640x360. Segment times are milliseconds in the original file. The inspected AT&T still puts a four-line condition below its advertised monthly price. Preserve fine print and timestamps.
- Scored budgets range from $120 to $215. Deadlines follow the cutoff by two days (98), three (290) or four (112). The 418 cost, 52 net and 30 volume cases use 33 secondary metrics with 490 ceilings and ten floors. Only 36 rows supply unit value and ten supply incentive cost. Questions also specify signed terms, minimum evidence, attribution, source audits, benchmarks, placement approvals and test feasibility.

## Settlement, accounting and caps

Delivery dates span 2025-02-18 to 2026-12-09. No in-scope delivery postdates cutoff. Across 201 scored cases, 54 outcome snapshots, 11 secondary snapshots and 184 limits were published or effective too late. In SQL filter delivery_date, reported_on and effective_on before choosing the latest visible event or metric snapshot and latest effective (scope_id, ad_id) limit. Funnel events and final outcomes are separate. Check measurement_definition for definitional differences.

Neither reports table has a status column. The latest matching numeric observation is confirmed when settled and complete. All 62 null outcome counts and 77 null secondary numerators have a settlement date. An expected future result without a value is pending. Missing evidence and undefined rates are unavailable. A measured incomplete interval is partial_window, including the 19 partial landing-session exports. Only forecasts are projected. The 270 gold primary results were confirmed. Gold secondary checks comprise 110 passes, 96 failures and 64 pending. No gold row uses partial_window or projected.

Of 1,239 scopes, 726 are eligible, 468 ineligible and 45 external. Eighty eligible scopes have no dollar cap. Zero blocks spending. All 59 sample allocations fit their scope totals, six also have active ad limits, and all budgets reconcile. Apply both ceilings. remaining_capacity counts units. There is no shared-cap column. Eighteen questions give dated group terms. The reason field contains 20 signed indivisible quotes and 20 signed finance bookings. For the 20 requests specifying floor rounding use floor(price * qualifying count / historical spend), then subtract per-order incentives and booking price for net value. Six product comparisons state prices inline. Two fixed-option requests prescribe a combined projected secondary rate, one also constrains each market.

## Evaluation implications

On December 13 the downloaded marketing_requests.csv matched all 500 release rows in order across every field. After normalizing CRLF to LF the SHA-256 digest was d45e308cdb36840182453fe3453baa2040ae7262230ec956323349f5d8444719. The offline input check retrieved 30 briefs, 1,629 unique deliveries, 96 comparisons and 146 segment records within the selected cases and cutoffs. This measures evidence availability only.

Gold covers 34 cost, two net and one volume request. Zero, one, two and three placements occur in 2, 13, 20 and 2 plans. Review exact amounts, abstention, settlement, disqualifications, arithmetic and the numeric switch condition. Target one or two short sentences. Of 270 metric entries, 266 include spend and qualifying count and four include secondary counts. Seven plans have creative advice, two omit reference. Seven plans contain nine comparisons. All 752 citations must resolve to retrieved evidence. Contract checks use all 37. Reserve the ten smallest SHA-256 case hashes for later held-out decision scoring.
