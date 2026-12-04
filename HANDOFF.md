# Handoff — simulated LLM optimizer and two-host acceptance

**Checkpoint: 2026-12-03. Resume with the physical LAN test.** The simulated V1 demonstration is complete. The open question is whether a second machine can drive 20 concurrent clients against one persistent review server while meeting the latency target and preserving every acknowledged ticket, reviewer outcome, and charge.

## What is already working

- **Product scope.** V1 compares two ticket-classification policies by cost per correctly classified ticket, with quality and latency limits. The functional requirements F1–F7 and the simulated versus live milestones are in [plan.md](plan.md).
- **Decision workflow.** With seed 42, the release simulator promoted the cheaper equivalent candidate, held the late-billing candidate until eight missing bills arrived, and rejected the candidate that misrouted urgent billing tickets. The historical hold was reproducible. These are simulated results.
- **Review app.** The application persists tickets, predictions, corrections, and the simulated billing ledger. Optimizer traces and outcomes join through opaque IDs. Review and reconciliation work in either order. The app persists its data across restarts.
- **Local load and recovery.** The implementation handoff reported HTTP p95 of 159.9 ms at 20 concurrent local clients against a 250 ms target. The three crash tests covered interruption after provider billing, after review commit, and after optimizer reconciliation. Recovery used a durable submission journal, review outbox, and idempotent billing.
- **Latest reported verification.** The implementation handoff reported 55 passing tests, including a 24-ticket manifest audit, restart readability, and detection of an orphaned provider bill. The physical two-host run is pending.

## Tomorrow's runbook

Use the same project revision on both machines. Run the commands from the project directory in PowerShell. Use synthetic tickets and a trusted private network. Replace the example IP with Host A's actual private IPv4 address in both commands. Pick a fresh data directory for this run; the stress harness reuses deterministic submission IDs for the same seed and load level.

**1. Start the server on Host A.** Keep this terminal open. Host A owns the SQLite files throughout the test.

```powershell
python -m llm_optimizer review-app --host 192.168.1.10 --port 8765 --data-dir .\lan_acceptance_01
```

**2. Run the client on Host B.** Open the server URL from Host B first to confirm connectivity. Run the workload once and retain the terminal report as well as the manifest.

```powershell
python -m llm_optimizer stress-test --base-url http://192.168.1.10:8765 --levels 1,5,20 --tickets-per-client 8 --seed 42 --http-p95-target-ms 250 --manifest-out .\host_b_manifest.json
```

Expect 8, 40, and 160 tickets at the respective levels, totaling 208 tickets and 624 submit, review, and reconcile operations. Record observed requests, HTTP status counts, network errors, and p95 for each level. The remote integrity status should read `PENDING_AUDIT`.

**3. Audit on Host A.** Copy Host B's manifest into the project directory on Host A. In a second terminal there, run:

```powershell
python -m llm_optimizer audit-manifest --data-dir .\lan_acceptance_01 --manifest .\host_b_manifest.json
```

**4. Check persistence from both sides.** Stop the server on Host A using Ctrl+C. Restart it with the exact command and directory from step 1. Repeat the step 3 audit with the original manifest. From Host B, retrieve one ticket listed in that manifest at `http://192.168.1.10:8765/api/tickets/<ticket_id>`. Compare its ID, confirmed queue, and reconciled charge with the manifest entry.

## Acceptance record

### Physical two-host LAN run — **PENDING**

| Check | Pass criterion | Result to fill in |
|---|---|---|
| Client workload | 208 tickets, 624 completed operations, expected success statuses, zero network errors | Pending |
| Client latency | HTTP p95 ≤ 250 ms at each level | 1 client: ___ / 5: ___ / 20: ___ ms |
| Host A integrity | Audit exits 0; every acknowledged ID, review, and charge matches; zero duplicate charges and unexplained provider bills | Pending |
| Restart | Same manifest passes again; Host B retrieves the same saved receipt | Pending |

### Simulated single-machine LAN-IP baseline — **PASSED (2026-12-04, physical two-host run still pending)**

Label: **simulated on a single machine** (Windows, Python 3.13.3, LAN IP `192.168.0.102:8765`, `--seed 42`, `--levels 1,5,20`, `--tickets-per-client 8`, `--http-p95-target-ms 250`). `synchronous=FULL` and HTTP/1.0 were kept unchanged. All 55 unit/crash tests passed.

| Run | Data dir | 1-client p95 (ms) | 5-client Req/s | 5-client p95 (ms) | 20-client Req/s | 20-client p95 (ms) | Audits (pre / post restart) | Post-restart receipt |
|---|---|---:|---:|---:|---:|---:|---|---|
| Before optimization | `.\sim_acceptance_02` | 34.1 | 148.2 | 50.0 | 116.1 | 393.3 (FAIL) | `exit=0` / `exit=0` | Match (`tkt_f3c88ab13c67`) |
| After — Run 1 | `.\sim_opt_01` | 31.9 | 198.9 | 36.6 | 269.7 | 97.9 (PASS) | `exit=0` / `exit=0` | Match (`tkt_b303509e9563`) |
| After — Run 2 | `.\sim_opt_02` | 30.4 | 196.7 | 35.3 | 278.6 | 101.2 (PASS) | `exit=0` / `exit=0` | Match (`tkt_ccf05c81d1de`) |
| After — Run 3 | `.\sim_opt_03` | 29.0 | 191.7 | 39.5 | 287.6 | 92.0 (PASS) | `exit=0` / `exit=0` | Match (`tkt_304d9d11eda2`) |

Post-optimization multi-process sweeps on the same machine (`.\sim_opt_sweep_2`, `.\sim_opt_sweep_5`, `.\sim_opt_sweep_10`):
- **2 processes (40 concurrent clients):** 416/416 tickets, 1,248/1,248 ops, 0 HTTP 503s, 20-client p95 `168.4–175.3 ms`, 0 duplicate charges, 0 missing tickets.
- **5 processes (100 concurrent clients):** 1,039/1,040 tickets (1 submit shed), 0 review/reconcile 503s, 20-client p95 `370.3–378.0 ms`, 0 duplicate charges, 0 missing tickets.
- **10 processes (200 concurrent clients):** 1,891/2,080 tickets, 189 submit 503s, 156 review 503s, 160 reconcile 503s, 20-client p95 `653.2–672.2 ms`, 0 duplicate charges, 0 missing tickets.

> **Note:** Because these runs were simulated on a single machine, the supported-topology claim ("one remote machine driving up to 20 concurrent clients against one persistent application server under this workload") remains **pending** until the physical two-host runbook above passes.

If a check fails, retain the original server directory, manifest, and client output for diagnosis. Use a fresh directory for a new run. If every check passes, record the date, revision, client/server environment, measured results, and the supported topology: **one remote machine driving up to 20 concurrent clients against one persistent application server under this workload**.

Public hosting, multiple interchangeable application servers, and real-provider savings are separate milestones. The current handoff requires no new features before the LAN run.
