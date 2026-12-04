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

## Try it yourself

Everything below runs on one machine. Use synthetic tickets only. Replace every example token with your own random strings, and never commit tokens or API keys.

### What is and is not verified

| Claim | Status |
|---|---|
| Mock-provider workflow, billing integrity, restart durability, crash recovery | Verified by the test suite and by single-machine stress runs. |
| 20 concurrent clients under the 250 ms HTTP p95 target | Verified on one machine only (clients and server on the same PC, over loopback and a LAN IP). **Not verified across two physical machines.** |
| Token auth, HTTPS through Caddy, backup and restore, health and metrics | Verified on one machine. |
| Real provider path (OpenAI or Anthropic API) | Built and tested against a **local fake server**. Not yet confirmed against a live provider. |

### 1. No key needed: the simulated provider

```powershell
python -m llm_optimizer simulate-release --scenario cheaper-same-quality --seed 42
python -m llm_optimizer review-app --data-dir .\review_app_data --port 8765
```

Open `http://127.0.0.1:8765`. Results from this mode are simulated, not real cost savings.

### 2. Load test and integrity audit (one machine)

Start the server in one terminal, then in a second terminal:

```powershell
python -m llm_optimizer stress-test --base-url http://127.0.0.1:8765 --levels 1,5,20 --tickets-per-client 8 --seed 42 --http-p95-target-ms 250 --manifest-out .\my_manifest.json
python -m llm_optimizer audit-manifest --data-dir .\review_app_data --manifest .\my_manifest.json
```

Expect 208 tickets and 624 operations. The audit must exit 0 with zero duplicate charges and zero unexplained provider bills. Use a fresh data directory for each run, and judge latency on the table the stress test prints. Running clients and server on the same machine inflates latency, so a result near the target does not prove the target on a real network.

### 3. Turn on authentication

Binding to anything other than loopback is refused unless tokens are set.

```powershell
$env:LLM_OPT_SUBMITTER_TOKENS = "<your-submitter-secret>"
$env:LLM_OPT_REVIEWER_TOKENS  = "<your-reviewer-secret>"
python -m llm_optimizer review-app --host 127.0.0.1 --port 8765 --data-dir .\my_data
```

The stress client reads `LLM_OPT_SUBMITTER_TOKEN` and `LLM_OPT_REVIEWER_TOKEN`, or the `--submitter-token` and `--reviewer-token` options. For HTTPS through Caddy see [deploy/Caddyfile](deploy/Caddyfile), [deploy/README.md](deploy/README.md), and the `--ca-file` option of `stress-test`.

### 4. Try a real provider (optional, costs money)

Do this only on a throwaway data directory and with a spend cap you are happy to lose. The app refuses to start with a real provider unless a positive daily cap is set and the model has a known price.

```powershell
$env:LLM_OPT_PROVIDER = "openai"          # or "anthropic"
$env:LLM_OPT_MODEL = "gpt-4o-mini"        # must be in the price book, or set the price variables below
$env:LLM_OPT_DAILY_SPEND_CAP_USD = "2.00"
$env:OPENAI_API_KEY = "<your key>"        # ANTHROPIC_API_KEY for anthropic
python -m llm_optimizer review-app --host 127.0.0.1 --port 8765 --data-dir .\live_data
```

Then run a small batch, for example `--levels 5 --tickets-per-client 4` (20 tickets), and audit it as in section 2. The 250 ms latency target applies to the simulated provider only, so raise `--http-p95-target-ms` for real calls.

- **Models not in the built-in price book:** set both `LLM_OPT_PRICE_INPUT_PER_1M` and `LLM_OPT_PRICE_OUTPUT_PER_1M` (USD per million tokens), and optionally `LLM_OPT_PRICE_CACHED_INPUT_PER_1M`. Without them the app refuses to start.
- **OpenAI-compatible chat-completions services:** use `LLM_OPT_PROVIDER=openai` with `LLM_OPT_PROVIDER_BASE_URL` set to the service's base URL, and put the service's key in `OPENAI_API_KEY`. Only the chat-completions API is supported, not `/responses` or Anthropic-style endpoints.
- **Reasoning models:** answers are capped at 64 output tokens, so a model that spends them on hidden reasoning may return empty or cut-off output. Prefer a non-reasoning model.
- **Terms of service:** check that your plan allows API use from your own software. OpenCode Go, for example, documents itself as designed for OpenCode and other coding agents and requires a session header on chat requests, so it is not supported here.
- **Dollar caps are estimates.** Recorded spend comes from the usage the provider reports. A call that is billed but fails is not counted, so leave a margin below your real limit, and set a hard limit in your provider's dashboard too.
- If a provider call fails, the app returns a generic 502 and hides the provider's error detail on purpose. Check your key, model name and network first.

### 5. Backups, health and metrics

```powershell
python -m llm_optimizer backup --data-dir .\my_data --out-dir .\my_backups --keep 14
python -m llm_optimizer restore --backup-dir .\my_backups\<backup_folder> --data-dir .\restored_data
python -m llm_optimizer outbox-status --data-dir .\my_data
```

Backups contain customer ticket text and are not encrypted, so protect them like the data directory. `GET /healthz` needs no token. `GET /metrics` needs the reviewer token.

### Known limits

- Single SQLite server on one machine: no failover and no multiple application servers.
- Plain HTTP unless you put the Caddy proxy in front. Do not expose the app port directly to a network.
- Not designed for the open internet or for several isolated tenants.
- Under overload beyond roughly 40 to 100 concurrent clients on one machine, the server answers 503 instead of slowing down. Acknowledged tickets are never lost.

Run the test suite:

```powershell
python -m unittest discover -s tests -v
```
