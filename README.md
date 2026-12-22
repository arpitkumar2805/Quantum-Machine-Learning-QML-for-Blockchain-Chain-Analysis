# Quantum Machine Learning (QML) for Blockchain Chain Analysis

**Live Ethereum Wallet Risk Monitoring with a Classical Random Forest Baseline & a PennyLane Quantum Kernel SVM Experiment**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/quantum-PennyLane%200.45.1-purple.svg)](https://pennylane.ai/)
[![Scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/backend-Flask-green.svg)](https://flask.palletsprojects.com/)
[![Web3.py](https://img.shields.io/badge/blockchain-web3.py-3C3C3D.svg)](https://web3py.readthedocs.io/)

> **Quantum disclaimer:** The quantum model in this project runs on PennyLane's `default.qubit` **local classical state-vector simulator** (`shots=None`, exact analytic simulation, 2 qubits, non-entangling `AngleEmbedding`). It never touches real quantum hardware, and **this project does not claim quantum computational advantage**.

A full-stack Flask application that evaluates Ethereum wallet activity for fraud risk using **two separate, never-blended models** — a leakage-safe classical **Random Forest** baseline and an experimental **Quantum Kernel SVM** — backed by TreeSHAP explanations, immutable run artifacts, a full prediction-trace/audit system, background job tracking, and two strictly separated operating modes:

- **Live Monitoring Mode** (`web3.py` persistent WebSocket `eth_subscribe("newHeads")` push subscription with exponential-backoff reconnect, or HTTP polling fallback) — active only when `ETHEREUM_RPC_URL` is configured.
- **Offline Historical Replay** (replays the bundled labeled `ethereum_fraud.csv` dataset through the exact same pipeline, with zero fabricated timestamps or block numbers).

For deeper reading, see [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md).

---

## System Architecture

```mermaid
flowchart TD
    A["1. Ethereum Data<br/>(Offline CSV or Live WebSocket newHeads)"] --> B["2. Clean & Validate 6 Features<br/>(9,841 raw -> 7,121 clean wallets)"]
    B --> C["3. Leakage-Safe Split & Scale<br/>(80/20 Stratified BEFORE StandardScaler)"]
    C --> D["4A. Classical Model<br/>Random Forest (All 6 Scaled Features,<br/>3-fold CV, threshold = 0.4816)"]
    C --> E["4B. Quantum Model (Simulator)<br/>PCA (6 -> 2, 50.78% var.) + 200/50 Balanced<br/>PennyLane 2-Qubit Ry AngleEmbedding + SVC"]
    D --> F["5. Flask API + TreeSHAP + SQLite<br/>(app.db, joblib artifacts, Audit Trace)"]
    E --> F
    F --> G["6. Web Dashboard (Browser)<br/>(HTTP polling every 4-8s, Both Opinions Separate)"]
```

- **Backend ↔ Ethereum Node (Live Mode):** Real WebSocket (`AsyncWeb3` + `WebSocketProvider` with `eth_subscribe('newHeads')` in `services/ethereum_client.py` and `services/live_monitor_service.py`), with automatic reconnect and exponential backoff (capped at 60 s). Falls back to HTTP polling when configured with an `http(s)://` RPC URL.
- **Browser Dashboard ↔ Flask Backend:** Lightweight HTTP polling (`setInterval` in `static/script.js` every 8 s for monitor status and 4 s for system activity logs).

---

## Dataset & Preprocessing Pipeline

- **Source:** Bundled Kaggle Ethereum Fraud Detection dataset (`ethereum_fraud.csv`).
- **Raw dataset:** `9,841` rows × `51` columns — `7,662` legitimate (`FLAG=0`, 77.86%) and `2,179` fraudulent (`FLAG=1`, 22.14%).
- **Cleaning:** `dropna()` and `drop_duplicates()` (no synthetic imputation or zero-fallback) → **`7,121` clean wallets**: `5,771` legitimate (**81.04%**) and `1,350` fraudulent (**18.96%**).
- **Verified offline feature schema (`FEATURE_SCHEMA_VERSION = 1.0.0`, 6 features):**
  - `val_in` (`total ether received`)
  - `val_out` (`total Ether sent`)
  - `sent_tnx` (`Sent tnx`)
  - `received_tnx` (`Received Tnx`)
  - `avg val sent`
  - `avg val received`
  - *Note:* `avg gas received` is cataloged in `services/feature_service.py` as live-only (`offline_available: False`) because `ethereum_fraud.csv` has no gas columns — it is never substituted with a proxy column.
- **Leakage safety (`ml/classical.py`):** Stratified 80/20 split (`random_state=42` → `5,696` train / `1,425` test) happens **before** fitting `StandardScaler` and `PCA(n_components=2)` on the **training fold only**. The Quantum pipeline (`ml/quantum_model.py`) **reuses** the classical run's fitted scaler, PCA, and split indices (`preprocessing.joblib`) rather than refitting.

---

## Verified Experimental Results

Metrics below are taken directly from the persisted run artifacts (`classical_metrics.json` — run `classical_20261022T051755Z_cf954233`, and `quantum_metrics.json` — run `quantum_20261022T051802Z_95f7cfa0`):

| Metric | Classical Random Forest | PennyLane QSVM (2-Qubit Simulator) |
| :--- | :---: | :---: |
| **Input features** | 6 `StandardScaler`-scaled features | 2 PCA components (50.78% var. retained) |
| **Train / Test size** | 5,696 / 1,425 wallets | 200 / 50 wallets (balanced subsample) |
| **Test class prior** | 18.95% Fraud / 81.05% Legit | 50.00% Fraud / 50.00% Legit |
| **Accuracy** | **89.96%** | 60.00%* |
| **Precision (Fraud)** | **73.09%** | 55.56% |
| **Recall (Fraud)** | 74.44% | **100.00%** |
| **F1-Score** | **73.76%** | 71.43% |
| **ROC-AUC** | **0.9224** | 0.7216 |
| **PR-AUC** | **0.8279** | 0.7412 |
| **Confusion Matrix** `[[TN, FP], [FN, TP]]` | `[[1081, 74], [69, 201]]` | `[[5, 20], [0, 25]]` |
| **Compute time** | 1.67 s train / 0.0098 s infer | 13.21 s train K / 3.31 s test K / 0.001 s SVC fit / 0.0149 s infer |

*\***Class-prior caveat:** Raw Accuracy is **not** a like-for-like comparison between the two runs because the quantum test subsample is forced 50/50 balanced (naive baseline = 50% accuracy), while the classical test fold preserves the real 18.95% fraud prevalence (naive baseline = 81.05% accuracy). Precision, Recall, F1, ROC-AUC, and PR-AUC are fairer metrics to compare.*

**Key model details:**
- **Random Forest (`ml/classical.py`):** `n_estimators=100`, tuned via 3-fold `StratifiedKFold` `GridSearchCV` using recall-weighted F-beta (`RECALL_WEIGHT_BETA = 1.5`, dialed back from an earlier `2.0` setting). Best parameters: `max_depth=None`, `min_samples_leaf=4`, `class_weight='balanced_subsample'`, CV score `0.7115 ± 0.0229`, out-of-fold decision threshold = **`0.4816`**.
- **Quantum Kernel SVM (`ml/quantum_model.py`):** PennyLane `0.45.1`, device `default.qubit` (`shots=None`), 2 qubits, non-entangling `AngleEmbedding(rotation='Y')` followed by `adjoint(AngleEmbedding)(rotation='Y')`. Kernel entry $K(x_1, x_2) = P(|00\rangle) = |\langle\psi(x_1)|\psi(x_2)\rangle|^2$ fed into `SVC(kernel='precomputed', C=1.0)`. `decision_function` outputs are uncalibrated SVM margin distances, not calibrated probabilities.
- **Honest takeaway:** Random Forest achieves substantially better overall ranking and precision (**0.9224 vs. 0.7216 ROC-AUC**, fewer false positives). QSVM achieves **100% recall (0 FN)** on the 50-wallet balanced test set, but flags **20 of 25** legitimate wallets as fraud (`TN=5`), illustrating the precision–recall trade-off and why recall should never be viewed in isolation.

---

## Generated Visualizations

| PCA Projection (Train-Fold Only) | Correlation Heatmap |
| :---: | :---: |
| ![PCA Scatter](static/graphs/pca_scatter.png) | ![Correlation Heatmap](static/graphs/correlation_heatmap.png) |

| Random Forest Confusion Matrix | Feature Importance |
| :---: | :---: |
| ![Classical Confusion Matrix](static/graphs/classical_cm.png) | ![Feature Importance](static/graphs/feature_importance.png) |

| Classical vs Quantum Comparison | Fraud Class Distribution |
| :---: | :---: |
| ![Model Comparison](static/graphs/model_comparison.png) | ![Fraud Distribution](static/graphs/fraud_distribution.png) |

---

## Repository Layout

```text
.
├── app.py                     # Flask app factory, CORS, rate limiting, request logging
├── config.py                  # All runtime configuration, from environment variables only
├── .env.example               # Every configuration variable this app reads
├── run.sh                     # Convenience startup script
├── ethereum_fraud.csv         # Bundled historical labeled dataset (9,841 rows x 51 cols)
├── classical_metrics.json     # Persisted metrics snapshot (latest verified classical run)
├── quantum_metrics.json       # Persisted metrics snapshot (latest verified quantum run)
├── ARCHITECTURE.md            # Detailed multi-layer system architecture
├── PROJECT_GUIDE.md           # Plain-English walkthrough of how everything works
├── requirements.txt
├── routes/                    # Thin Flask blueprints (15 blueprints)
│   ├── dataset_routes.py      #   /dataset/metadata, /features/catalog, /upload, /analyze
│   ├── preprocess_routes.py   #   /preprocess (whole-dataset preview only)
│   ├── classical_routes.py    #   /train/classical (background job)
│   ├── quantum_routes.py      #   /train/quantum (background job), /predict/quantum
│   ├── predict_routes.py      #   /predict
│   ├── trace_routes.py        #   /trace/wallet, /predict/trace, /trace/<id>, /trace
│   ├── monitor_routes.py      #   /monitor/*, /replay/*
│   ├── runs_routes.py         #   /runs, /runs/<id>, /runs/<id>/status
│   ├── artifacts_routes.py    #   /artifacts/<run_id>/<artifact_name>
│   ├── alerts_routes.py       #   /alerts, /alerts/<id>
│   ├── system_routes.py       #   /system/* (activity log)
│   ├── health_routes.py       #   /health
│   ├── results_routes.py      #   /results
│   ├── chat_routes.py         #   /chat
│   └── web_routes.py          #   /
├── services/                  # Business logic (18 modules)
│   ├── blockchain_service.py  #   active dataset access + wallet lookup
│   ├── feature_service.py     #   canonical feature catalog + schema version
│   ├── dataset_validation_service.py
│   ├── classical_service.py / quantum_service.py
│   ├── explanation_service.py #   TreeSHAP local (per-wallet) explanations
│   ├── trace_service.py       #   prediction trace & verification
│   ├── live_monitor_service.py #  MODE 1: Live Monitoring (web3.py, WS + polling)
│   ├── live_scoring_service.py #  Score live rolling-window wallet activity
│   ├── replay_service.py      #   MODE 2: Offline Historical Replay
│   ├── job_service.py         #   background job queued/running/completed/failed
│   ├── ethereum_client.py, run_service.py, alert_service.py
│   ├── analysis_service.py, assistant_service.py, preprocessing_service.py
├── ml/                        # ML & QML pipelines
│   ├── classical.py           #   Random Forest (6 scaled features, leakage-safe)
│   ├── quantum_model.py       #   PennyLane 2-qubit QSVM (reuses saved scaler/PCA)
│   ├── preprocess.py          #   whole-dataset preview (visualization only)
│   ├── analysis.py, assistant.py
├── schemas/                   # Request validation (JSON, files, numeric bounds, addresses)
├── storage/                   # SQLite stores (runs/jobs/alerts/traces) + model artifacts
├── utils/                     # errors, structured logging, validators, rate limit, caches
├── templates/index.html       # Dashboard HTML
├── static/                    # script.js, style.css, vendor/, graphs/
└── tests/                     # pytest test suite
```

---

## Getting Started

### 1. Prerequisites
- Python 3.10+ (developed and tested on 3.14)

### 2. Install

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
```

Nothing is required to run in the default **Offline Historical Replay** mode — every variable has a safe default. Key variables (see `.env.example` for all of them):

| Variable | Purpose | Default |
|---|---|---|
| `DATA_SOURCE_MODE` | `historical` (offline replay) or `live` | `historical` |
| `ETHEREUM_RPC_URL` | Enables **Live Monitoring Mode** when set (`http(s)://` or `ws(s)://`) | empty (live mode disabled) |
| `ETHEREUM_RPC_FALLBACK_URL` | Secondary RPC endpoint tried if primary fails | `wss://ethereum-rpc.publicnode.com` |
| `ETHEREUM_NETWORK`, `POLL_INTERVAL_SECONDS`, `MONITOR_WINDOW_BLOCKS`, `MAX_MONITORED_WALLETS` | Live monitor tuning | see `.env.example` |
| `GROQ_API_KEY` | Enables the LLM-backed assistant; offline fallback used if unset | empty |
| `RANDOM_SEED` | Reproducible train/test splits | `42` |
| `MODEL_ARTIFACT_DIR`, `DATABASE_PATH` | Where trained-run artifacts / SQLite live | `model_artifacts`, `storage/app.db` |

### 4. Run

```bash
python app.py
# or: ./run.sh
```

On first run, the app pre-trains the classical and quantum models against the bundled dataset and listens on `http://localhost:5050` (auto-fallback to `5051` / `8080` / `8000` / `5000` if busy).

### 5. Run Tests

```bash
python -m pytest tests/ -q
```

Verified locally: **`121 passed`**.

---

## API Reference (Summary)

All responses are JSON: `{"success": true, "data": ...}` or `{"success": false, "error": "...", "error_type": "...", "request_id": "..."}`, with an `X-Request-ID` header for log correlation.

| Method & Path | Purpose |
|---|---|
| `GET /health` | Liveness + DB connectivity check |
| `GET /dataset/metadata` | Active dataset rows, SHA-256, feature schema version |
| `GET /features/catalog` | Canonical feature catalog (offline/live availability) |
| `POST /upload` | Upload a replacement CSV dataset (validated, 32 MB limit) |
| `GET /analyze` | Dataset statistics + correlation heatmap |
| `POST /preprocess` | Whole-dataset preprocessing preview (visualization only) |
| `POST /train/classical` | Queue classical Random Forest training (`{run_id, status: "queued"}`) |
| `POST /train/quantum` | Queue PennyLane QSVM training |
| `GET /runs`, `GET /runs/<id>`, `GET /runs/<id>/status` | Background job / run history and status |
| `GET /artifacts/<run_id>/<artifact_name>` | Download a persisted run artifact |
| `POST /predict` | Classical prediction for a manual wallet feature vector |
| `POST /predict/quantum` | Quantum Kernel Experiment prediction |
| `POST /predict/trace` / `POST /trace/wallet` | Full prediction trace (by address or features) |
| `GET /trace/<id>`, `GET /trace` | Retrieve / list past traces |
| `GET /monitor/status`, `POST /monitor/start`, `POST /monitor/stop`, `GET /monitor/events` | Live Monitoring Mode control & status |
| `POST /monitor/wallets`, `DELETE /monitor/wallets/<address>` | Manage monitored wallets |
| `GET /monitor/wallets/<address>/activity` | Raw observed activity in current rolling block window |
| `POST /monitor/wallets/<address>/score` | Score observed live activity with classical + quantum models |
| `GET /replay/status`, `POST /replay/row`, `POST /replay/batch` | Offline Historical Replay |
| `GET /alerts`, `GET /alerts/<id>` | Alert history |
| `POST /chat` | Assistant (Groq-backed if configured, offline fallback otherwise) |

---

## What's Real vs. What's Simulated

- **Classical baseline:** Real `scikit-learn` `RandomForestClassifier`, leakage-safe (split before scaling/PCA), persisted with full metadata/metrics/artifacts.
- **Quantum Kernel Experiment:** Real 2-qubit `AngleEmbedding` circuit executed on PennyLane's `default.qubit` — **a local classical simulator**, no real quantum hardware, no entanglement yet, and no quantum advantage claimed.
- **Live Monitoring Mode:** Real `web3.py` WebSocket push subscription (`newHeads`) with exponential-backoff reconnect, or HTTP polling fallback, active only when `ETHEREUM_RPC_URL` is configured.
- **Offline Historical Replay:** Uses the bundled `ethereum_fraud.csv`; never fabricates block numbers or timestamps.
- **No fabricated data anywhere:** No `Math.random()` stats, no hardcoded KPIs, no fake progress percentages.

## Security & Observability

- Strict boundary validation on uploads, JSON bodies, numeric values (rejecting `NaN`/`Infinity`), and Ethereum addresses.
- Raw Python exception messages are never leaked to API clients; unexpected errors return a generic message + `request_id`.
- Ethereum RPC URLs (which may contain API keys) are redacted to `scheme://host` before logging or returning in `/monitor/status`.
- Same-origin CORS by default (opt-in via `ALLOWED_ORIGINS`) and per-IP rate limiting via `flask-limiter`.
- Structured JSON logs with `request_id` / `trace_id` / `run_id` / `source_mode` / `duration_ms`.

## Limitations & Future Work

1. **Qubit count & PCA loss:** 2 qubits capture only **50.78%** of feature variance; extending to 4–8 qubits preserves more signal.
2. **No entanglement:** Current circuit uses single-qubit $R_y$ rotations only; entangling maps (`ZZFeatureMap` / `PauliFeatureMap` with CNOT layers) are planned.
3. **Subsample & class prior:** Evaluating on matched class priors (e.g., using kernel approximations such as Nyström sampling) will enable a strict like-for-like comparison.
4. **Probability calibration:** Adding Platt scaling / isotonic calibration for QSVM decision margins.
5. **Hardware testing:** Validating circuits under realistic noise on cloud superconducting QPUs.

## Contributors

- **Mrs. Yashaswini Nag MN** (Guide) — Dept. of CSE (Cyber Security), RNS Institute of Technology, Bengaluru
- **Mr. Vishesh J** — Dept. of CSE (Cyber Security), RNS Institute of Technology, Bengaluru
- **Arpit Kumar** (`arpitkumar23cy@rnsit.ac.in`)
- **Aryan P** (`aryanprevankar23cy@rnsit.ac.in`)
- **Thanushree M S** (`thanushreems23cy@rnsit.ac.in`)

## License

MIT License.
