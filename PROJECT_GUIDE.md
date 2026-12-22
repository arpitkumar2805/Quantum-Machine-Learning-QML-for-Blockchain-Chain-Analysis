# Project Guide — How This Whole System Actually Works

This document exists for one reason: so you (or anyone else touching this
project) can understand **what every part of the app does, why it's built
that way, and how data actually flows through it** — without having to
read every source file. It's written to be read top to bottom once, then
used as a reference.

> **Quantum disclaimer** (repeated here because it matters everywhere in
> this document): the quantum model in this project runs on PennyLane's
> `default.qubit` **local simulator**. It is a real, executable quantum
> machine learning workflow — but it never touches real quantum hardware,
> and this project never claims a quantum computational advantage.

---

## 1. The one-sentence version

This app answers one question — **"is this Ethereum wallet doing something
fraudulent?"** — two different ways (a classical Random Forest and an
experimental quantum kernel model), records exactly how it arrived at
each answer, and can either replay that question against a historical
dataset or (when configured) against a live Ethereum node.

## 2. Why the project is structured the way it is

The whole design rests on one non-negotiable rule the project was built
under: **never show a number, a chart, or a claim that isn't backed by a
real computation.** Every architectural decision below traces back to
that rule.

- **No hardcoded stats, no `Math.random()`, no fake progress bars.**
  If something hasn't been computed yet, the UI says so explicitly
  ("Not yet trained", "Not available") instead of showing a plausible
  fake number.
- **Two clearly separated models, never blended.** The classical Random
  Forest and the quantum kernel SVM can (and do) disagree on the same
  wallet. The app shows both opinions honestly instead of silently
  picking a winner or averaging them.
- **Every prediction is traceable.** Instead of "trust the model," every
  wallet analysis produces a full audit trail: what raw data went in,
  what got computed at each step, and what each model actually output.
- **Two explicit data modes, never mixed.** "Offline Historical Replay"
  (a static, labeled CSV) and "Live Monitoring Mode" (a real Ethereum
  RPC connection) are kept structurally separate so historical data can
  never masquerade as live data.

Everything else — the folder layout, the background-job system, the
security hardening — exists to make those four promises actually hold up
under real use, not just in a demo.

---

## 3. Backend architecture — the layers, and why each one exists

```
Browser (templates/index.html + static/script.js)
        │  fetch() calls to JSON API
        ▼
routes/          ← thin HTTP layer: parse request, call a service, return JSON
        │
        ▼
services/        ← the actual business logic
        │
        ▼
ml/              ← the model implementations (Random Forest, quantum kernel)
        │
        ▼
storage/         ← SQLite (runs/jobs/alerts/traces) + files (model_artifacts/)
```

**Why split it this way instead of one big `app.py`?** The original
version of this project (before this rebuild) was a single Flask file
with all the logic inline. That made it impossible to test anything in
isolation, and impossible to tell "is this a routing bug or a model
bug?" Splitting into layers means:
- `routes/` never contains business logic — if you're debugging *what*
  the app decided, you skip straight to `services/`.
- `services/` never touches Flask (`request`, `jsonify`) — so the same
  logic that runs inside a web request also runs from a test, or from
  the command line, unchanged.
- `ml/` never knows about HTTP, jobs, or storage — it's pure "given this
  data, train this model" code, which is what makes it independently
  testable and what makes the quantum-vs-classical comparison fair (both
  go through the same shape of pipeline).

### The pieces, one by one

- **`app.py`** — builds the Flask app, registers every route blueprint,
  and wraps every single request with two things: a **correlation ID**
  (so you can grep the logs for one request's whole story) and a
  **centralized error handler** (so no matter what breaks, the client
  gets clean JSON instead of a raw Python traceback).
- **`config.py`** — the *only* place environment variables are read.
  Nothing else in the codebase calls `os.environ` directly for app
  config. This is why rotating an API key or switching data modes never
  requires touching code.
- **`services/blockchain_service.py`** — the single source of truth for
  "what dataset is currently active." Everything else (analysis,
  training, wallet lookup) asks this service for data rather than
  reading a CSV path itself.
- **`services/feature_service.py`** — the **canonical feature catalog**.
  This is important: it doesn't just list feature names, it documents
  *where each one comes from* and *whether it's actually usable yet*.
  For example, "average gas paid" is a real, meaningful feature — but
  the historical CSV has no gas data at all, so the catalog marks it
  `offline_available: false` instead of the old (and wrong) approach of
  quietly substituting an unrelated column and pretending it was gas
  data.
- **`ml/classical.py`** — trains a real scikit-learn `RandomForestClassifier`.
  The one methodological detail that matters most here: **the
  train/test split happens before the scaler and PCA are fit.** This
  sounds like a small detail but it's the difference between a real
  accuracy number and an inflated, leaked one — if you scale using
  statistics computed from data the model will later be "tested" on,
  the test isn't honest anymore.
- **`ml/quantum_model.py`** — trains the quantum kernel SVM. It
  deliberately *reuses* the classical model's already-fitted scaler
  instead of fitting its own, so both models are evaluated on
  identical, fairly-prepared data — same reasoning as above, applied
  consistently.
- **`services/trace_service.py`** — the audit-trail system (Section 6
  goes deep on this).
- **`services/job_service.py`** — training a model can take several
  seconds (the quantum one especially, since it runs real circuit
  simulations). Instead of making the browser hang on a POST request,
  training happens in a background thread; the API returns immediately
  with a job ID, and the frontend polls "is it done yet?" — showing the
  *real* stage the training is on (`training_model`,
  `computing_test_kernel_matrix`, etc.), never a fake percentage, because
  there's no way to know true percentage progress on ML training without
  lying about it.
- **`services/live_monitor_service.py`** / **`services/replay_service.py`**
  — Section 7 covers these two modes in full.
- **`storage/`** — two kinds of persistence: SQLite for anything you'd
  want to query/list (job status, alerts, saved traces), and plain files
  under `model_artifacts/runs/<run_id>/` for anything large or binary
  (the trained model itself, plots, logs). This split exists because
  SQLite is bad at storing multi-megabyte binary blobs, and a filesystem
  is bad at "give me the 10 most recent things."
- **`utils/`** — cross-cutting concerns that don't belong to any one
  feature: centralized error types, structured logging, input
  validators, and a thread-safe cache wrapper (needed once training
  moved to background threads — two training runs finishing at the same
  moment must never corrupt the "currently active model" in memory).

---

## 4. How a single request actually flows, end to end

Take the most important one — **"analyze this wallet"** — as a concrete
example, since it touches almost every layer:

1. Browser calls `POST /predict/trace` with either a wallet address or
   raw feature values.
2. `routes/trace_routes.py` validates the JSON body and hands off to
   `services/trace_service.py`.
3. If a wallet address was given, `trace_service` asks
   `blockchain_service.find_wallet_row()` to look it up in the active
   dataset. If it's not found, the request fails with a clear 404 — it
   never invents feature values for a wallet that doesn't exist.
4. The raw feature values get scaled using the **classical model's own
   fitted scaler** (loaded from `services/classical_service.py`'s cache).
5. The scaled values go through the real trained Random Forest
   (`model.predict_proba`) **and separately** through the real trained
   quantum kernel SVM (`services/quantum_service.py` → `ml/quantum_model.py`,
   which re-executes the actual PennyLane circuit against stored
   reference vectors).
6. A **local, per-wallet explanation** is computed via TreeSHAP
   (`services/explanation_service.py`) — this is different from, and
   more specific than, the model's *global* feature-importance chart.
7. Every one of those steps gets appended to a `timeline` list with a
   real timestamp — this becomes the "Live Analysis Trace" you see in
   the UI.
8. The whole record — raw evidence, feature evidence, both models'
   outputs, a final risk verdict, and the timeline — gets saved to
   SQLite (`storage/trace_store.py`) and returned to the browser.
9. `static/script.js` renders it directly from that JSON — it does not
   compute, guess, or reformat any number; it just displays what the
   backend already decided.

---

## 5. Classical vs. Quantum — kept separate on purpose

This is one of the most important design decisions in the whole app, so
it's worth being explicit:

| | Classical (Random Forest) | Quantum (Kernel Experiment) |
|---|---|---|
| What it is | `scikit-learn RandomForestClassifier` | 2-qubit `AngleEmbedding` circuit → precomputed-kernel SVM |
| Where it runs | Native Python/CPU | PennyLane `default.qubit` **local simulator** |
| Score meaning | Fraction of trees voting "fraud" | Distance from an SVM decision boundary |
| Is the score a "confidence"? | Not independently calibrated — labeled as such everywhere it's shown | Not a probability at all — explicitly labeled "uncalibrated decision score" |
| Which one decides the final risk level | **This one.** `final_result.selected_model` is always `classical_random_forest` | Shown as supplementary evidence only |

**Why does the quantum model not get to decide the final risk level?**
Because it's explicitly an *experiment* — smaller training samples (the
kernel matrix computation is expensive), a 2-dimensional feature
reduction (PCA down to 2 components, since that's what maps onto 2
qubits), and no claim of being better than the classical baseline. The
honest thing to do is show it side by side and let a human see when it
agrees or disagrees with the classical model — not to silently average
two very different kinds of scores together.

---

## 6. The Prediction Trace — what "auditable" actually means here

A trace has five sections, and each one exists to answer a specific
question a skeptical reviewer would ask:

1. **Raw evidence** — *"what do we actually know about this wallet?"*
   Real transaction counts and ETH flow if the wallet was found in the
   dataset; if a field genuinely isn't available (e.g. gas fees, or
   individual transaction hashes — the historical dataset has neither),
   it's marked `null` with a written reason, never a zero.
2. **Feature evidence** — *"what did we actually feed the model?"* The
   raw values, their standardized (scaled) versions, and any statistical
   warnings (e.g. a value that's a 3+ standard-deviation outlier
   relative to the training data).
3. **Classical evidence** — the Random Forest's raw output probabilities,
   its decision threshold, and the TreeSHAP local explanation for *this
   specific wallet* (not the model's general feature importance).
4. **Quantum evidence** — the actual circuit diagram (see Section 8), the
   device it ran on, the kernel comparison against reference wallets
   ("kernel evidence"), and the decision score with its calibration
   disclaimer.
5. **Final result & timeline** — the risk level (LOW/MEDIUM/HIGH, with
   the exact percentage thresholds shown, not hidden), a plain-language
   explanation built by filling a template with the real numbers above
   (never free-text generation — this keeps the explanation exactly as
   trustworthy as the numbers it quotes), and the real event timeline.

## 7. Live Monitoring vs. Offline Historical Replay

- **Offline Historical Replay** is the default and (in this environment)
  the only mode that's actually been run, since no Ethereum RPC endpoint
  is configured. It replays rows from `ethereum_fraud.csv` through the
  *exact same* trace pipeline described above — same code path, just a
  pre-recorded input. It is always labeled "Offline Historical Replay"
  in the API and UI, and it never invents a block number or timestamp,
  because the dataset doesn't have one.
- **Live Monitoring Mode** only activates when `ETHEREUM_RPC_URL` is set.
  It connects via `web3.py` — a real WebSocket subscription
  (`eth_subscribe("newHeads")`) if the URL is `ws://`/`wss://`, or HTTP
  polling otherwise — and tracks real block numbers, ingestion lag, and
  (for any wallets you ask it to watch) real transaction activity pulled
  from real blocks. This code is implemented and unit-tested, but **has
  not been run against a real Ethereum node** in this environment.

---

## 8. The frontend, section by section

The UI is one page with 10 tabs (a "tablist" in accessibility terms —
you can navigate them with arrow keys, not just clicks). Every tab is
lazy-loaded: it only calls its APIs the first time you open it, then
polls or refreshes as needed. Nothing on any tab is computed in
JavaScript — every number comes from a `fetch()` call to a real endpoint.

### 1. Overview
Calls `/analyze` (real dataset stats), `/monitor/status` (is live mode
on?), and `/results` (are the models actually trained yet, and with what
accuracy?). This tab exists to answer "is the system healthy and ready?"
at a glance — it deliberately checks the *actual in-memory model cache*
via `/results` rather than the job-history table, because a model
trained automatically at startup wouldn't show up in job history but is
absolutely trained and usable.

### 2. Live Monitor
Calls `/monitor/status`, `/monitor/events`, and lets you start/stop
monitoring and add/remove watched wallet addresses. The "real event log"
here only ever shows events the backend actually logged (block observed,
provider connected, provider error) — never a spinner pretending
something is happening.

### 3. Dataset & Provenance
Calls `/dataset/metadata` to show the exact dataset in use — its row
count and a **SHA-256 hash of its content**. The hash matters: it's how
you can prove two runs used the identical dataset, or notice that they
didn't. Also hosts the Offline Historical Replay controls
(`/replay/status`, `/replay/row`).

### 4. Feature Engineering
Calls the new `/features/catalog` endpoint, showing the full feature
catalog including features that *aren't* usable yet and exactly why
(e.g. gas data requiring live monitoring). This tab is the one place in
the UI that's deliberately honest about a limitation rather than hiding
it.

### 5. Classical Baseline
Triggers `/train/classical` (a background job — see Section 3) and
polls it to completion, then shows the real confusion matrix, ROC/PR
curves, and feature importance plots generated by that specific run.

### 6. Quantum Kernel Model
Same pattern as above for `/train/quantum`, but also displays: the
**"PennyLane Local Simulator" tag** (required to appear here, and it
does), the real circuit diagram, and the qubit/device/shots metadata —
see Section 8 below for how the diagram is guaranteed to be real.

### 7. Wallet Risk Classifier
A form for manually entering a wallet's feature values, calling
`/predict`. Shows the classical model's verdict plus its local (SHAP)
explanation — visually and structurally separate from the global
feature-importance chart in tab 5, so it's never confused with it.

### 8. Trace & Verification
Calls `/predict/trace` (or looks up a wallet by address) and renders the
full 5-section trace described in Section 6, including the real
timeline.

### 9. Alerts & Run History
Calls `/runs` and `/alerts`. Run history shows the real `queued` /
`running` / `completed` / `failed` state of every background job, plus
the actual named stage it's on. Alerts are shown honestly empty unless a
real detection has raised one — there's no public "create a fake alert"
button anywhere.

### 10. Assistant & Docs
A chat interface to `/chat` (Groq-backed when `GROQ_API_KEY` is set,
with an offline fallback otherwise), plus a documentation accordion
explaining the live/offline distinction, the quantum disclaimer, and how
risk levels are decided. All chat text is HTML-escaped before being
displayed, so a message (yours or the assistant's) can never inject
executable content into the page.

---

## 9. Circuit diagram honesty — how "real" is actually enforced

The quantum circuit diagram you see in the UI isn't hand-drawn ASCII art
— it's produced by calling PennyLane's own `qml.draw()` function
directly on the exact circuit object (`QNode`) that was just executed,
using the real feature values from that run. There's an automated test
(`tests/test_completeness.py::test_circuit_export_matches_actual_qnode_output`)
that independently rebuilds the same circuit and asserts the diagram it
produces is **byte-for-byte identical** to what the API returned — this
is the strongest verification available short of you re-running it
yourself.

---

## 10. Security & observability, briefly

- Every uploaded file, every JSON body, every numeric input (including
  rejecting `NaN`/`Infinity`, which Python's own JSON parser otherwise
  accepts silently), and every wallet address is validated before use.
- No exception ever returns its raw Python message to the browser —
  unexpected errors get a generic message plus a **request ID** you can
  quote; the real details go to the server log, tagged with that same
  ID, so nothing is lost, it's just not exposed.
- Every log line is structured (JSON) and carries whichever of
  `request_id` / `trace_id` / `run_id` / `source_mode` / `duration_ms` /
  `error_category` apply — so one request's whole story (HTTP call →
  background job → trace) can be reconstructed from the logs.
- Secrets (the Groq API key) live only in `.env` (never committed —
  `.env.example` is the template that ships with git, and it never
  contains a real value). Ethereum RPC URLs get the same treatment even
  though they're config, not a secrets file: they can embed a provider
  API key in the URL path, so any connection-failure message is redacted
  to scheme+host before it can reach a log line or the `/monitor/status`
  API response.
- CORS is off by default (same-origin only) and opt-in via
  `ALLOWED_ORIGINS`; rate limiting is on by default (in-memory, per-IP),
  with a stricter ceiling on `/chat` (proxies paid Groq calls) and the
  two training endpoints than the app-wide default.

---

## 11. What to look at if you want to change something

- **Change a model's behavior** → `ml/classical.py` or `ml/quantum_model.py`.
- **Change what a feature means / add a feature** → `services/feature_service.py`.
- **Change an API's shape** → the relevant file in `routes/`, plus the
  matching function in `services/`.
- **Change the UI** → `templates/index.html` for structure, `static/script.js`
  for behavior/API calls, `static/style.css` for appearance.
- **Change how something is validated** → `schemas/` (request-level) or
  `utils/validators.py` (shared rules).
- **Understand what's actually tested** → `tests/` — one file per
  subsystem, readable as executable documentation of exactly what's
  guaranteed to work.
