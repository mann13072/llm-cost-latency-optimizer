# LLM cost and latency optimizer

## Purpose and first deployment

The optimizer helps an application owner answer one question per feature. Which configuration delivers a successful user task at the lowest measured cost while meeting that feature’s quality and latency requirements?

Start with a server-side wrapper around one existing model call. The application owns the definition of success and the final authority to switch policies. The provider owns inference, including GPU scheduling and the KV cache. The wrapper can change the request, model selection, call sequence, and reuse of eligible results. It can observe provider internals only through signals the provider exposes.

The first deployment assumes access to one application backend and one feature with observable outcomes. A ticket classifier is the running example. The intended queue, confirmed by a reviewer, supplies a quality label. A streaming assistant could use the same accounting modules with different latency instrumentation and outcome labels.

## Request path and feedback

```mermaid
flowchart TD
    A[Application backend] --> B[Feature wrapper and task trace]
    B --> C[Select approved feature policy]
    C --> D[Prepare prompt and context]
    D --> E{Eligible exact response hit?}
    E -->|Hit| H[Return result]
    E -->|Miss or disabled| F[Provider adapter]
    F --> G[Model provider]
    G --> F
    F --> H
    B -. task events .-> I[Trace and cost store]
    F -. attempt events .-> I
    H -. completion event .-> I
    A -. later outcome .-> I
    I --> J[Feature diagnostics and offline replay]
    J --> K[Controlled live experiment]
    K --> L[Versioned policy registry]
    L -. approved configuration .-> C
```

Measurement starts with the existing model, original prompt, and existing request path. Replay and policy analysis run outside the user request. A process-local copy of the approved policy lets the application serve traffic if the registry is unavailable. The original application configuration is the initial default.

## Module boundaries

| Module | Responsibility and interface | What can be tuned or diagnosed |
|---|---|---|
| 1. Feature wrapper | Accept a feature ID, task ID, authorized tenant scope, and application input. Start the task clock. Link model attempts, retrieval, tool calls, and eventual outcomes to that task. Browser clients enter through the application server. | Missing outcome labels, duplicate calls, sequential dependencies, and time before the first provider call. |
| 2. Policy selector | Read the active policy for the feature and assign any experiment arm. Return the model, prompt version, cache permissions, output limit, deadline, and fallback rules. Pin the version for the task. | Compare one fixed model per feature first. Add conditional routing only when a signal available before inference identifies a validated subset. |
| 3. Prompt and context builder | Turn feature input into the provider’s required message and tool format. Version templates and retain message roles. Keep repeated instructions and tool definitions stable. Place variable content later where task semantics allow. | Input length, unnecessary history, retrieval size, and changes that disrupt prefix reuse. Test quality whenever content, order, or truncation changes. |
| 4. Cache handling | Pass native prefix-cache settings and usage through the adapter. Optionally look up an exact completed response for features approved for reuse. | Compare cached-input tokens, cache write charges, and time to first answer. Measure exact-response hits separately because they avoid the provider call altogether. |
| 5. Execution and provider adapters | Translate the approved request into native provider fields. Normalize visible output, streaming events, finish status, and usage. Enforce a shared deadline across attempts. Expose capabilities such as streaming, tool calls, and cached-token reporting. | Provider/model choice, connection reuse, retry budget, output length, and time spent in fallback. Reject incompatible policies before rollout. |
| 6. Trace and cost accounting | Receive task and attempt events asynchronously. Attach the applicable price version, preserve raw usage categories, and aggregate all attempts into the task cost. | Missing usage, cache economics, retry spend, and discrepancies against provider billing. |
| 7. Diagnostics and evaluation | Group traces by feature, policy, and workload. Replay candidate policies on representative inputs and compare paired outputs against the same rubric or labels. | Identify which stage dominates slow tasks, estimate achievable savings, and locate quality failures by input class. |
| 8. Experiment and policy registry | Store versioned feature policies, traffic assignment, acceptance criteria, and the previous approved version. Run a limited live comparison and support rollback. | Verify actual savings, user-visible latency, corrections, and failures before promoting a policy. |

### Integrating a different application

For each application, provide **a hook** at the model call, **a feature definition** describing success and acceptable latency, and **an adapter** for any unsupported provider. A batch worker can report job completion and validated records. A streaming backend can report first visible text, disconnects, and completed turns. Both emit the same task and attempt identities. Where an existing gateway already supplies usage events, join them by attempt ID and designate one billing record per attempt.

## Measurement contract

| Record | Minimum fields |
|---|---|
| Task | Task ID, feature, scoped tenant identifier, policy version, experiment arm, start, finish, status, and cache disposition. |
| Stage or attempt | Unique event ID, task ID, parent span, attempt ID where applicable, operation, provider/model, start/end, first visible answer time where applicable, finish reason, and retry or fallback reason. |
| Usage | Provider request ID if available, model revision if exposed, input/output token categories, cache reads/writes, billed units, currency, price version, and usage completeness. Preserve unavailable values as unknown. |
| Outcome | Task ID, outcome definition and version, label source, success/failure, and observation time. Track pending outcomes separately. |

Use elapsed timers on the process that observes each interval. For streaming, measure request start to first visible answer at the client when possible. Keep server time to first content as a separate metric if client timing is unavailable. Count tool events, response headers, and empty chunks separately from answer text.

- **Time to first visible answer** includes application preparation, retrieval, network transit, provider queueing and prefill, plus any buffering before display. A hosted API often exposes only their combined effect.
- **Visible generation rate** can be estimated as tokens after the first visible token divided by the time from first to last visible token when those counts and timestamps are available. Chunk batching limits precision. Hidden reasoning and tool output need separate accounting.
- **Total task time** runs from task entry to completion, including tool calls, retries, and postprocessing. Use the critical path for parallel operations. Adding overlapping span durations overstates user wait time.
- **Cost per successful task** equals all attributable cost for a mature task cohort divided by its successful tasks. Include failed attempts, fallback, applicable cache writes/storage, and serving overhead when comparing hosted and local options. Show outcome coverage and cost coverage alongside the result. A zero-success cohort has no defined ratio.
- **Cost calculation** uses provider-specific, non-overlapping billing categories. For example, when a provider reports 1,000 total input tokens including 800 cached reads, price 200 ordinary input tokens and 800 reads. Pricing all 1,000 as ordinary input and adding the reads would double count.

## Bottleneck diagnosis

Inspect individual slow traces, then compare distributions for the same feature, model, input size, output size, and concurrency range. Report sample counts, median, and p95. Use p99 when the sample supports it. Change one variable per experiment.

| Symptom | Measurement that distinguishes likely causes | First experiment |
|---|---|---|
| Long wait before the provider call | Compare retrieval, application queue, prompt construction, and connection setup spans where observable. | Optimize the largest measured stage. Parallelize independent retrieval calls if they dominate. |
| First answer slows as input grows | Compare first-content time by input length and reported cached-input fraction under similar load. | Hold model and output settings fixed. Compare stable-prefix and current prompts on realistically spaced requests. |
| Sudden first-answer spikes at similar input sizes | Compare direct and proxied requests against the same provider under matched load. Inspect rate-limit events, local queue depth, retries, and buffering. | Interleave direct and proxied measurements. Leave provider queueing as a hypothesis unless the provider exposes timing. |
| First answer is fast but completion is slow | Split visible generation duration, output length, tool waits, and postprocessing. | If output length dominates, test a shorter output contract and track truncation and task success. |
| Cheap calls produce expensive tasks | Compare attempts per task, validation failures, fallback spend, and later user retries. | Compare the full cascade with one fixed model on the same task cohort. |
| Replay predicts savings but live quality declines | Inspect corrected labels, abandonment, and misses by traffic segment and policy version. | Return to the previous approved policy and add representative failures to the next evaluation set. |

## Correctness and failure behavior

- **Cache scope.** An exact-response key includes authorized data scope, effective input, model, parameters, and prompt/tool versions. Include source-data versions or a freshness limit where relevant. Enable reuse only when serving a prior answer is acceptable. Provider prefix caching continues to generate a fresh answer.
- **Partial streams.** If the provider fails before visible output, a policy may permit a bounded retry. Once output has been delivered, surface the interruption and record partial usage. Replaying a tool action requires application-level idempotency.
- **Incomplete accounting.** A disconnect can leave a billable attempt without final usage. Keep the attempt, mark its usage incomplete, and reconcile with provider records when available. Deduplicate event redelivery by event ID.
- **Privacy and availability.** Keep provider credentials on the server. Collect timing and usage without prompt text by default. Offline replay needs an explicitly selected dataset with appropriate access, redaction, and retention. Telemetry outages should surface as missing coverage while the normal request path continues.

## Build sequence and release decisions

1. **Define one pilot.** Pick the feature, current provider/model, observable success label, maximum acceptable quality loss, p95 latency budget, and minimum worthwhile savings. Choose these values with the feature owner.
2. **Trace one real task end to end.** Verify request/attempt linkage, timestamps, outcome capture, and billed units. Check arithmetic on a fixed example and confirm how missing usage and retries are represented.
3. **Establish the baseline.** Collect representative traffic, record coverage and sample counts, and reconcile spend. Identify the largest avoidable cost and the largest measured delay. They may occur in different stages.
4. **Test one change.** For repeated long prefixes, test native caching. For expensive classification, replay one cheaper fixed model. Compare paired outcomes against the baseline. Use deterministic labels when possible and calibrate subjective scoring against human judgments.
5. **Run a live canary.** Assign comparable traffic to an unchanged control and the candidate. Keep conversations in one arm. Promote only when cost, quality, and latency meet the predeclared criteria with sufficient evidence. If the estimate is inconclusive, retain the baseline.
6. **Expand from measured demand.** Introduce an exact-response cache when eligible duplicates represent meaningful spend. Test semantic caching in shadow mode and measure wrong answers among proposed hits. Benchmark local-first execution on the intended hardware, including escalation frequency and end-to-end p95. Introduce a shared gateway when multiple services need centralized enforcement and its overhead and outage behavior have been tested.

The first usable release ends at step 5 for one feature. Its deliverable is an observed decision to adopt or reject one change, with cost per successful task, quality, latency, and measurement coverage for both policies.

Design rationale and evidence gaps are documented in the [original architecture research](LLM%20cost%20optimizer%20architecture.md).
