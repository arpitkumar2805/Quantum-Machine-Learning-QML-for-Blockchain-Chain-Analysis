# Architecture

This document answers three questions directly: **what is this project
for, what does it actually do, and how is it built.** For a
section-by-section walkthrough of the frontend and a narrative
explanation of "why," see [`PROJECT_GUIDE.md`](./PROJECT_GUIDE.md). This
document is the structural reference.

> **Quantum disclaimer:** the quantum model in this project runs on
> PennyLane's `default.qubit` **local simulator**. It is a real,
> executable quantum machine learning workflow — it never runs on real
> quantum hardware, and no quantum computational advantage is claimed
> anywhere in this project.

---

## 1. Purpose

**Problem:** given an Ethereum wallet address (or its transaction
history), decide whether it looks fraudulent — and be able to show,
after the fact, exactly why that decision was made.

**What this project is:** a system that scores wallets two independent
ways (a classical model and an experimental quantum model), records a
full audit trail for every score, and can source the wallet data either
from a static historical dataset or from a real, live Ethereum node.

**What this project is not:**
- Not a production fraud-detection service — it's a research/demo
  platform built to be honest about its own limitations.
- Not a quantum-advantage claim — the "quantum" model is a real quantum
  circuit, simulated on a classical computer, benchmarked against (and
  currently outperformed by) the classical baseline.
- Not a chain-wide surveillance tool — it only tracks wallets you
  explicitly tell it to watch.

---

## 2. Goals and explicit non-goals

| Goal | How it's enforced |
|---|---|
| Every displayed number is real | No `Math.random()`, no hardcoded KPIs; missing data is shown as "not available," never guessed |
| Every prediction is auditable | The trace system (Section 6) records raw input → feature values → each model's output → final verdict |
| Classical and quantum results are never blended | Two separate result objects, two separate score interpretations, one explicit "selected model" for the final verdict |
| Historical data can never pass as live data | Two structurally distinct modes (Section 7), each response labeled with `source_mode` |
| Failures are safe and explainable | Centralized error handling, no raw stack traces returned to the client, correlation IDs in every response |

| Explicit non-goal | Why |
|---|---|
| Claiming quantum advantage | Not measured, not true here, not the point |
| Running on real quantum hardware | Out of scope — PennyLane's local simulator only |
| Fully automated live fraud alerting | Live monitoring tracks real wallet activity and can be scored on demand, but there's no autonomous alert-generation loop yet |
| Multi-user auth / accounts | Single-operator tool as built |

---

## 3. System architecture (layers)

```
┌─────────────────────────────────────────────────────────────────┐
│  Browser — templates/index.html + static/script.js + style.css   │
│  (10-tab dashboard; every number comes from a fetch() call)       │
└───────────────────────────────┬───────────────────────────────────┘
                                 │ JSON over HTTP
┌────────────────────────────────▼──────────────────────────────────┐
│  routes/            Flask blueprints — parse request, call a       │
│                      service, return JSON. No business logic here. │
├──────────────────────────────────────────────────────────────────┤
│  services/           Business logic. Framework-agnostic —          │
│                      testable without Flask, HTTP, or a browser.   │
│    ├─ blockchain_service      active dataset access + lookup       │
│    ├─ feature_service         canonical feature catalog            │
│    ├─ dataset_validation_service                                   │
│    ├─ classical_service / quantum_service   train + predict        │
│    ├─ explanation_service     TreeSHAP local explanations          │
│    ├─ trace_service           the audit-trail system (Section 6)   │
│    ├─ live_monitor_service     MODE 1: real Ethereum RPC connection │
│    ├─ replay_service           MODE 2: offline historical replay    │
│    ├─ live_scoring_service     bridges live activity → a real score │
│    ├─ job_service              background job queued/running/…     │
│    └─ ethereum_client, run_service, alert_service                  │
├──────────────────────────────────────────────────────────────────┤
│  ml/                 The actual model implementations.             │
│    ├─ classical.py    scikit-learn RandomForestClassifier           │
│    ├─ quantum_model.py PennyLane quantum-kernel SVM                 │
│    ├─ preprocess.py    whole-dataset preview (visualization only)   │
│    └─ analysis.py, assistant.py                                    │
├──────────────────────────────────────────────────────────────────┤
│  storage/             Persistence.                                 │
│    ├─ SQLite (storage/app.db): runs/jobs, alerts, traces            │
│    └─ Filesystem (model_artifacts/runs/<run_id>/): trained models,  │
│       scalers, plots, logs — anything large or binary               │
├──────────────────────────────────────────────────────────────────┤
│  utils/               Cross-cutting: centralized errors, structured │
│                       logging, input validators, thread-safe caches │
└──────────────────────────────────────────────────────────────────┘
```

**Why layered this way:** `routes/` never contains a model-training call
or a feature calculation — it only translates HTTP ↔ Python calls. This
means every `services/` function can be (and is) called directly from a
test with no Flask app running at all, which is what makes the test
suite fast and the business logic provably correct independent of the
web framework.

---

## 4. Core subsystems

### 4.1 Dataset & feature layer
- **Source of truth for data:** `services/blockchain_service.py` — the
  only place that decides "what dataset is currently active." Everything
  else asks it, never reads a file path directly.
- **Feature catalog:** `services/feature_service.py` documents every
  feature the models could use, where it comes from, and — critically —
  whether it's *actually* computable from the current data source. A
  feature that sounds useful (e.g. average gas fee paid) but isn't
  present in the historical dataset is listed as unavailable, not faked
  from an unrelated column.
- **Validation:** `services/dataset_validation_service.py` rejects a
  dataset outright (missing label, one class, wrong types) rather than
  silently patching it up.

### 4.2 Classical ML
`ml/classical.py` trains a real `RandomForestClassifier`. The
methodological detail that matters most: **the train/test split happens
before the scaler and PCA are fit.** Fitting preprocessing on data the
model will later be evaluated against inflates the reported accuracy —
this pipeline never does that. Every training run is persisted in full
(model, scaler, metrics, plots, logs) under `model_artifacts/runs/<run_id>/`.

### 4.3 Quantum ML
`ml/quantum_model.py` trains a quantum-kernel SVM: a real 2-qubit
`AngleEmbedding` circuit executed on PennyLane's `default.qubit` device
(an exact, noiseless local simulator — `shots=None`), whose output
becomes a precomputed kernel matrix fed to `SVC(kernel='precomputed')`.
It deliberately **reuses** the classical model's already-fitted scaler
rather than fitting its own, so both models are compared on identical,
fairly-prepared data. The circuit diagram shown anywhere in this project
is produced by calling PennyLane's own `qml.draw()` on the actual
executed circuit — never hand-drawn — and this is independently verified
by an automated test that redraws the same circuit and asserts a
byte-for-byte match.

### 4.4 Background jobs
Training (especially the quantum model, which runs real circuit
simulations for every pair of samples) can take several seconds.
`services/job_service.py` runs it in a background thread and reports
real states only: `queued → running → completed | failed`, with a real
named "current stage" (`training_model`, `computing_test_kernel_matrix`,
…) — never a fabricated percentage, because there's no way to know true
progress on ML training without inventing a number.

### 4.5 Security & observability
Every input (uploaded files, JSON bodies, numeric values — including
rejecting `NaN`/`Infinity`, which Python's JSON parser otherwise accepts
silently — and Ethereum addresses) is validated at the boundary. No
exception ever returns its raw Python message to the client (this
includes `/health`, whose DB-connectivity error is logged server-side
only and reported to callers generically); unexpected errors get a
generic message plus a request ID, with full detail logged server-side
only. Every log line is structured (JSON) and carries whichever of
`request_id` / `trace_id` / `run_id` / `source_mode` / `duration_ms` /
`error_category` apply, so one request's whole story can be
reconstructed from the logs alone.

RPC URLs (which can embed a provider API key, e.g. Infura/Alchemy) are
redacted to scheme+host before they can reach a log line, `last_error`,
or the public `GET /monitor/status` response — see
`services/ethereum_client.redact_rpc_url[_from_message]`, applied at
every connection-failure path in `services/live_monitor_service.py`.

CORS is opt-in and disabled by default (`config.ALLOWED_ORIGINS`, empty
= no cross-origin access) since the frontend is same-origin, served by
this same Flask app. Rate limiting (`flask-limiter`, in-memory storage —
appropriate for this single-process dev server) applies a default
ceiling app-wide plus stricter per-endpoint limits on `/chat` (proxies
paid Groq API calls) and the training endpoints
(`config.RATE_LIMIT_CHAT` / `RATE_LIMIT_TRAINING`).

---

## 5. Data flow — the three flows that matter

### 5.1 Training a model
```
POST /train/classical
  → routes/classical_routes.py
  → services/job_service.submit()   (allocates a job ID, returns immediately)
  → [background thread]
      services/classical_service.train()
        → ml/classical.py: split → scale/PCA (train fold only) → fit RF → evaluate
        → storage/model_run_store: persist model + scaler + metrics + plots
        → storage/run_store: mark job "completed"
  → client polls GET /runs/<id>/status until "completed"
```
`POST /train/quantum` follows the same shape, except it *loads* (rather
than re-fits) the classical run's saved scaler/PCA before running the
quantum kernel computation.

### 5.2 Scoring a wallet (the trace system)
```
POST /predict/trace  { wallet_address | raw feature values }
  → services/trace_service.analyze_wallet()
      1. Resolve the wallet (dataset lookup, or use given values)          → raw evidence
      2. Scale the features using the active classical model's own scaler → feature evidence
      3. Run the classical model                                          → classical evidence
      4. Run the quantum model (if trained)                               → quantum evidence
      5. Compute a local (per-wallet) TreeSHAP explanation
      6. Decide a risk level from the classical model's probability, using
         explicit, visible thresholds
      7. Persist the whole record (SQLite) and return it
```
Every step above appends a real timestamped entry to the trace's
`timeline` — this is what "auditable" means in this project: not a log
message, a structured record you can retrieve again later by trace ID.

### 5.3 Live monitoring → a live score
```
POST /monitor/start          (only works if ETHEREUM_RPC_URL is set)
  → services/live_monitor_service connects via web3.py:
      wss:// URL  → real eth_subscribe("newHeads") push subscription
      http(s) URL → polling of eth_blockNumber
  → for each new block, if wallets are being watched, fetches the block's
    real transactions and accumulates sent/received counts + ETH flow
    per watched wallet, over a rolling window (MONITOR_WINDOW_BLOCKS)

POST /monitor/wallets/<address>/score
  → services/live_scoring_service:
      1. Reads that wallet's REAL observed activity for the current window
      2. Maps it onto the model's feature format
      3. Runs it through the SAME trace pipeline as 5.2
      4. Labels the result source_mode: "live" with an explicit caveat:
         a short recent window is not the same statistical quantity as
         the lifetime aggregates the models were trained on
```

---

## 6. The two data modes, kept structurally separate

| | Offline Historical Replay | Live Monitoring Mode |
|---|---|---|
| Data source | `ethereum_fraud.csv` (~9,841 pre-labeled rows) | A real Ethereum node via `web3.py` |
| Activates when | Always available (the default) | Only when `ETHEREUM_RPC_URL` is configured |
| Block/timestamp info | Never fabricated — the dataset has none, so traces report it as `null` with a reason | Real block numbers and timestamps, observed live |
| Labeled in every response as | `source_mode: "historical"` | `source_mode: "live"` |

These are never allowed to blend: a trace is either honestly historical
or honestly live, and says which.

---

## 7. Technology choices, briefly

| Choice | Why |
|---|---|
| Flask (not FastAPI/Django) | Small surface area, synchronous by default (matches the mostly-CPU-bound ML workloads), background threads suffice for the job system without needing an async framework |
| scikit-learn RandomForest | The standard, well-understood classical baseline — nothing exotic, so it's a fair comparison point for the quantum experiment |
| PennyLane `default.qubit` | A real, widely-used quantum simulation framework; `default.qubit` gives exact (non-sampled) results, which is what makes the byte-identical circuit-diagram test possible |
| SQLite | Zero-ops embedded database — appropriate for a single-operator research tool; holds anything you'd want to query/list |
| Plain filesystem for model artifacts | SQLite is a poor fit for multi-megabyte binary blobs (trained models, plots); a directory per run is simple and inspectable |
| web3.py | The standard Python Ethereum client library; supports both the real-time WebSocket subscription and HTTP polling this project needs |
| Vanilla JS (no React/Vue) | The frontend is a dashboard over a JSON API, not a complex client-side application — a build step would add complexity without a matching benefit here |

---

## 8. Runtime model

Single Flask process. `app.py`'s `init_app_data()` pre-trains the
classical and quantum models against the bundled dataset at startup (in
historical mode), so the app is immediately usable. Background training
jobs and the live-monitor's block subscription both run as daemon
threads inside the same process — there is no separate worker process or
message queue; this is appropriate at the current scale (one operator,
one dataset, occasional retraining) and would be the first thing to
reconsider if this ever needed to serve multiple concurrent users.

---

## 9. Where things live (quick index)

| Question | File |
|---|---|
| What does a feature actually mean? | `services/feature_service.py` |
| How is the classical model trained? | `ml/classical.py` |
| How is the quantum model trained? | `ml/quantum_model.py` |
| How is a wallet scored + traced? | `services/trace_service.py` |
| How does live monitoring connect? | `services/live_monitor_service.py`, `services/ethereum_client.py` |
| How does a live wallet get scored? | `services/live_scoring_service.py` |
| What's validated, and how? | `schemas/`, `utils/validators.py` |
| What's actually guaranteed to work? | `tests/` (one file per subsystem) |
