# LLM Cost and Latency Optimizer

Zero-dependency Python 3.13 implementation of [Optimizer system design.md](Optimizer%20system%20design.md).

## Modules

| Design Module | Implementation |
|---|---|
| 1. Feature wrapper | [llm_optimizer/wrapper.py](llm_optimizer/wrapper.py) |
| 2. Policy selector | [llm_optimizer/policy.py](llm_optimizer/policy.py) |
| 3. Prompt & context builder | [llm_optimizer/prompts.py](llm_optimizer/prompts.py) |
| 4. Cache handling | [llm_optimizer/cache.py](llm_optimizer/cache.py) |
| 5. Execution & provider adapters | [llm_optimizer/adapters/](llm_optimizer/adapters/) (`mock`, `openai`, `anthropic`) |
| 6. Trace & cost accounting | [llm_optimizer/accounting.py](llm_optimizer/accounting.py), [llm_optimizer/store.py](llm_optimizer/store.py) |
| 7. Diagnostics & offline replay | [llm_optimizer/diagnostics.py](llm_optimizer/diagnostics.py), [llm_optimizer/replay.py](llm_optimizer/replay.py) |
| 8. Experiment & policy registry | [llm_optimizer/registry.py](llm_optimizer/registry.py) |

## Quick Start

Run a deterministic simulated release experiment across a fictional support shift (`cheaper-same-quality`, `late-billing`, or `cheap-but-wrong`):

```powershell
python -m llm_optimizer simulate-release --scenario cheaper-same-quality --seed 42
python -m llm_optimizer simulate-release --scenario late-billing --seed 42
python -m llm_optimizer simulate-release --scenario cheap-but-wrong --seed 42
```

Run the local persistent ticket-review web app (submit tickets, confirm/correct queues later, reconcile simulated bills in any order, persisted across restarts in SQLite):

```powershell
python -m llm_optimizer review-app --data-dir .\review_app_data --port 8765
```

Then open `http://127.0.0.1:8765`. Customer message text is stored only in `support_app.db`; optimizer telemetry (`traces.db`, `registry.db`) joins solely by opaque `ticket_id`.

Trace one ticket through the local dummy support backend, its simulated billing
ledger, and a reviewer label supplied independently on the command line:

```powershell
python -m llm_optimizer dummy-ticket --text "I was charged twice on my invoice" --confirmed-queue billing
```

The JSON receipt includes the prediction, reviewer match, opaque ticket and
provider request IDs, simulated USD charge and simulated latency. Change the
message and label to try other queues or a disagreement. Each invocation runs
in memory and requires no API key.

Run the full Steps 1–5 ticket-classifier pilot offline (no API keys required):

```powershell
python -m llm_optimizer pilot
```

Persist the SQLite databases and inspect cohorts:

```powershell
python -m llm_optimizer pilot --db-dir .\pilot_data
python -m llm_optimizer report --trace-db .\pilot_data\traces.db --feature ticket_classifier --policy v1_baseline_gpt4o --arm baseline
```

Run the test suite:

```powershell
python -m unittest discover -s tests -v
```
