# Campaign agent decisions

See [ANALYSIS.md](ANALYSIS.md) for the checkout audit, schemas and sample conventions.

- Use the case as the access boundary. Keep peer evidence available for comparison and out of allocation eligibility. Query publication dates before ranking snapshots. Validate active terms using both publication and effective dates.
- Collect primary keys from retrieved rows. Verify every reference at submission, including comparison IDs, creative citations and the campaign brief. Checking an ID does not by itself verify the prose it supports.
- Check secondary percentages with integer cross-products and compute dollar arithmetic with Decimal. Scope and ad caps both bind. A minimum test buy is separate from rollout. A forecast never overwrites observed history.
- Two result types have no positive training examples. A numeric partial export can be partial_window. An empty unsettled report stays pending. Projected requires a forecast. Never use either as a settled observation.
- Groq is the default. Set LLM_PROVIDER explicitly to switch to OpenAI, Anthropic, Gemini or OpenRouter. The sample run used OpenRouter's free routes. The ledger distinguishes provider charges from estimates.
- Cache all slides as one extraction and use segment windows to select frames. Sampled frames cannot prove the absence of a cue throughout a clip. Confirm specific placement requirements separately before relying on them.
- Score the planner separately from the contract tests. The latter only establish that the worked examples can be represented and verified.

The initial test run found seven failures. Retrieving a named peer by campaign and brand fixed the missing reference. Reading a second quoted amount with an omitted repeated unit description fixed six economics cases. Signed fixed options use the combined projected secondary rate, with an extra market check only when requested.

Replaying the 37 worked proposals exposed extra metric rows for ineligible audiences and rounding differences at exact half-cent ties. Keep excluded audiences in retrieval for explanations, restrict decision metrics to eligible scopes and round displayed values to nearest even. All 270 primary and secondary metric pairs agreed in this test using supplied placements.

The 57 named benchmark requests require a delivery lookup and citation. The 30 explicit completed-arm requests require inspecting the compared creatives and proposing a follow-up. The 20 placement reviews require checking funded copy or imagery. The evaluator reopens records independently and reports missing evidence. An optional separate judge reviews prose and visual interpretation. A deterministic pass alone cannot certify those claims.

## OpenRouter sample validation

The model selected placements and edits from cutoff-filtered evidence. The allocator applied the active ceilings to the selected priorities. Up to six cases shared a call. Eleven independent audits agreed on spend. Two fallback calls exhausted the token limit and required a resume. The adapter now retries an empty truncated free-route response once with reasoning disabled. A mocked regression test covers this retry.

One audit returned two named cases beside the expected wrapper. The parser now accepts explicit case keys in either location and rejects conflicts. The final evaluation used the saved live responses through the corrected parser, preserving the original ledger. See [sample verdicts](traces/or-verified/evaluation.md) and [sample usage](traces/or-verified/usage_report.md). The run reused cached visual observations. Earlier exploratory calls are outside the validation ledger.

Allocations, balances, primary and secondary metrics matched across 27 development and 10 reserved cases. The reserved split contains only cost-per-outcome requests. One reserved example was inspected during the smoke test, so this split cannot support a fully blind generalization claim. The three nonstandard objective samples provide very limited coverage.

In the seven nonempty comparisons, each plan matched the requested analysis or proposal status and arm counts. None matched the full comparison objects. Only one of seven creative reference sets matched literally. The evaluator did not run a separate language model judge. Manual review found the following issues.

- The opening frame in `case_01` and a point timestamp in `case_34` differ from the cited gold windows. Arm names and edit choices also differ.
- `case_05` omits claims per $100, `case_06` lacks a pooled cost calculation and `case_34` omits the two requested playback rates. Individual placement metrics do not answer these questions.
- `case_31` compares ceilings with historical spend. Remaining capacity depends on the proposed booking. The Northeast is full and only the West Coast can accept another $7.

The 500-case run has not started. The validation run used 24 attempts for 37 cases. Check the account's daily free quota before extrapolating the active run time to a delivery deadline.
