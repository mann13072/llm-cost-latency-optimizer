# V1 functional specification — LLM cost and latency optimizer

## Product purpose

The optimizer helps an application owner choose how to run an LLM-powered feature. Its objective is to **reduce the cost of a successful user task while preserving acceptable quality and response time**. V1 optimizes cost subject to a latency ceiling. A faster candidate that costs more can be reported as faster, but speed alone does not qualify it for promotion under this objective.

The first supported decision is a fixed-policy change for support ticket classification. The support application owns the ticket, queue prediction, and human review. The optimizer owns measurement, diagnosis, comparison, and the scoped release recommendation. The owner supplies one candidate, such as a cheaper model or a more cache-friendly prompt. V1 can suggest which change to test. Its verdict applies to the whole tested policy; attributing savings to a particular change requires isolating that change in the comparison.

## What the operator receives

V1 answers one operational question for a support team: **Can we replace the current ticket classification policy with one cheaper candidate for a specified set of tickets?** A policy identifies a model, prompt version, cache configuration, and retry settings. The classifier predicts a queue. The optimizer measures whether the prediction matches the reviewer-confirmed queue, how much the entire task costs, and how long it takes.

The operator gets one recommendation for one named experiment and eligible population: **promote**, **hold for more evidence**, or **reject and retain the current policy**. The report shows the reasons, denominators, and policy versions. Reviewing the result is the default. Applying it is an explicit action scoped to the same experiment and population.

## Product contract

| Item | V1 definition |
|---|---|
| User | An application engineer who owns a server-side ticket classifier and can obtain reviewed queue labels and provider usage. |
| Unit | One independently assigned ticket. Retries and fallbacks belong to that ticket. |
| Input | One run ID, two fixed policies, eligibility signals available before inference, randomized arm assignment, task traces, billed usage, and one versioned reviewer outcome per ticket. |
| Primary metric | Total attributable USD across all eligible mature tickets in an arm, including failed attempts, divided by correctly classified tickets. A zero denominator produces an undefined result. |
| Quality | Fraction of reviewed tickets assigned to the confirmed queue. Use a one-sided 95% upper bound on the loss in accuracy, measured in percentage points. |
| Latency | End-to-end p95 milliseconds per ticket, including retries, waiting, and fallback. |
| Output | Run ID, eligibility, observation cutoff, both policy versions, ticket counts, pending labels, cost and outcome coverage, cost per correct ticket, accuracy, quality-loss bound, p95 latency, verdict, and reasons. |

## Core functions and observable acceptance tests

These are the behaviors to build and verify regardless of the programming language, interface, or provider. Each row describes a user-visible capability and a test using known inputs.

| ID | The owner can… | Acceptance scenario |
|---|---|---|
| F1 | **See what one task cost and how long it took.** Join its policy, attempts, provider charges, timing, prediction, and independent reviewer outcome by opaque IDs. Show pending evidence explicitly. | A failed attempt costs $0.01 and a successful fallback costs $0.03. A reviewer later corrects the queue. The receipt shows one ticket, two attempts, $0.04, and an incorrect prediction. Receiving the same bill twice leaves the total at $0.04. |
| F2 | **Establish the baseline for a feature and eligible population.** See volume, spend, cost per correct ticket, accuracy, p95 latency, and coverage over a stated period. | Of 100 mature, fully reviewed tickets costing $10 in total, 80 are correct. Report 80% accuracy and $0.125 per correct ticket. Include the spend on the other 20. If none are correct, display an undefined unit cost. |
| F3 | **Locate a measurable source of cost or delay and select an experiment.** Distinguish application wait, provider-call duration, retries, and cache use where observable. Give the supporting measurement and one change to test. | Tickets with the same prompt length repeatedly hit a rate limit and retry. Attribute the observed extra attempts and waiting to those tickets. Provider queue time remains unknown unless independently measured. An unobservable bottleneck may legitimately produce no diagnosis. |
| F4 | **Screen one proposed policy on historical cases.** Compare both policies on the same labeled inputs and reveal regressions by predeclared class. | A cheaper policy misroutes urgent tickets that the baseline routes correctly. The replay shows those paired failures alongside its estimated savings. A favorable replay alone cannot authorize release. |
| F5 | **Determine whether the candidate works on eligible live traffic.** Assign comparable tickets, retain failures in their assigned arm, and evaluate both arms against the same cutoff, outcome definition, and label delay. | A billing-only run includes a retried billing ticket once in its original arm. Shipping traffic stays outside both cohorts. A reviewer correction received tomorrow cannot change yesterday’s as-of report. A newly dated report may include it. |
| F6 | **Get a reproducible decision with reasons.** Return the verdict, observed differences, uncertainty in quality loss, coverage, and the threshold responsible for each failed or unresolved check. | With sufficient evidence, 25% savings, a 1-point upper quality-loss bound, 800 ms candidate p95, and passing protected classes produce promote. A measured 1,100 ms candidate p95 with sufficient evidence produces reject. Unresolved billing that could reverse the savings result produces hold. |
| F7 | **Control whether and where the result takes effect.** Review is the default. Explicit application must identify the reviewed run, policy versions, and eligible population. | Applying an approved billing-only change leaves shipping on its existing policy. Rejecting a candidate retains the approved control. A stale decision cannot alter a newer run. |

## Measurement and decision rules

- **Unit and timing.** One submitted eligible ticket is one task. Measure elapsed time from classifier entry to prediction delivery or terminal failure. Count overlapping operations once in elapsed time. Reviewer delay belongs to outcome maturity. It is excluded from classification latency.
- **Spend.** Use attributable provider charges in USD across all attempts, including failed attempts and fallback. Record the price basis for usage-derived charges and identify them as estimates until reconciled. V1 measures provider spend. An infrastructure or labor saving requires separate evidence.
- **Quality.** Use the latest eligible reviewer label known at the cutoff under the run’s pinned outcome definition and version. A reviewed ticket with no usable prediction is incorrect. Show pending labels separately. Use the same maturity window for both arms. Cost coverage is the fraction of mature tickets with complete attributable costs; outcome coverage is the fraction with a known outcome.
- **Comparison.** Calculate savings as `1 − candidate cost per correct ticket / baseline cost per correct ticket`. Express accuracy loss as baseline accuracy minus candidate accuracy in percentage points. Undefined ratios cannot establish savings. The quality gate uses the one-sided 95% upper loss bound. Report the observed p95 for each arm.
- **Evidence and action.** Simulated results verify behavior. Historical replay screens candidates. Live observations support release decisions. Every report states its evidence source and cutoff. Review and application are separate operator actions.

## One operator workflow

1. **Register the comparison.** Pick the baseline and one candidate. Record the eligible population, protected classes, label maturity window, thresholds, and analysis cutoff before seeing the results. Keep tickets outside the experiment on their existing policy.
2. **Verify one ticket.** Trace a ticket from assignment to queue prediction, provider usage, final charge, and reviewer label. Confirm that a retry creates another attempt under the same ticket. Run paired replay on previously labeled tickets to catch obvious regressions before spending live traffic.
3. **Run one canary.** Assign eligible tickets to control or candidate by ticket ID. Preserve assignment and record actual policy use throughout the task. Reconcile usage and wait for both arms to have the same opportunity to receive reviewer corrections.
4. **Read one decision.** Compare mature cohorts from that run and cutoff. Surface insufficient evidence, missing costs, and protected-class failures in the report. An inconclusive run is a valid outcome.
5. **Apply the reviewed decision.** Promotion changes only the tested population. Rejection closes that experiment and keeps the approved control active. A stale run ID cannot change a newer experiment.

## Initial acceptance thresholds

Use the ticket pilot's thresholds as release defaults. The feature owner may replace them before a run. At least **20% lower cost per correct ticket**, a **quality-loss upper bound of at most 2 percentage points**, and **p95 total latency of at most 900 ms** are required for promotion. Require at least 40 mature tickets per arm, 90% outcome coverage, and 95% cost coverage. The sample floor alone never establishes quality. Protected classes must meet their predeclared limits. Missing candidate charges require an explicit defensible upper bound that preserves the required savings, or the verdict is hold.

## Delivery in three work packages

| Work package | Deliverable | Exit condition |
|---|---|---|
| 1. Functional verification | Exercise F1–F7 with known tickets, bills, labels, and timing. Record expected and observed behavior against each requirement. | The acceptance scenarios pass, including all three verdicts, missing billing, duplicate charges, and a critical-class failure. Reports identify simulated traffic. |
| 2. First application integration | Connect one classifier backend, one provider billing source, and one reviewer-label source through the existing wrapper and trace store. Use the same evaluator as the local pilot. | One real ticket reconciles end to end. A representative baseline establishes label delay, traffic volume, billing coverage, and latency before candidate traffic begins. |
| 3. Release validation | Run one bounded experiment on eligible tickets, inspect the decision with the owner, and exercise the scoped release action or retention path. | The operator can account for every eligible ticket, reproduce the decision at the recorded cutoff, and verify the resulting policy for both eligible and excluded tickets. |

**Simulated V1 demonstration — complete.** Run `python -m llm_optimizer simulate-release --scenario late-billing --seed 42` to see the same experiment at two observation cutoffs. The following acceptance results were reproduced with seed 42. Each run evaluated 400 eligible tickets, kept 36 excluded tickets on baseline, and left the decision unapplied.

| Scenario | Verified behavior |
|---|---|
| `cheaper-same-quality` | Promote with 96.7% simulated savings and a 1.25 percentage point upper bound on quality loss. |
| `late-billing` | Hold while eight candidate bills are missing. Promote after reconciliation. Re-evaluating the earlier cutoff reproduces the hold. |
| `cheap-but-wrong` | Reject despite 96.2% simulated savings. The candidate misroutes urgent billing tickets and the report identifies individual regressions. |

**Live validation is a separate milestone.** Work packages 2 and 3 require representative traffic, real billing, and independent reviewer outcomes. Their exit condition is a reproducible decision on one real feature. A hold or rejection can satisfy it. A production savings claim requires measured live savings.

## Scope boundary

General chat and conversation optimization, semantic response caching, local-to-cloud cascades, learned per-request routing, multi-tenant dashboards, and a standalone gateway are later product decisions. Existing general-purpose modules can support the ticket workflow. Expand V1 only to resolve a defect that affects its stated decision, measurement, or application.
