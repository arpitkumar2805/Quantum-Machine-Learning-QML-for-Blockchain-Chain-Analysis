# Quantum Machine Learning (QML) for Blockchain Analysis ⚡

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/quantum-PennyLane-purple.svg)](https://pennylane.ai/)
[![Flask](https://img.shields.io/badge/backend-Flask-green.svg)](https://flask.palletsprojects.com/)
[![LLM Powered](https://img.shields.io/badge/AI-Groq%20LLaMA%203.3-orange.svg)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A complete, production-grade **Quantum Machine Learning & Blockchain Security** web application for detecting fraudulent Ethereum transaction patterns. This project combines a **PennyLane Quantum Kernel Support Vector Machine (QSVM)**, a **Random Forest classical baseline**, a **Flask REST API**, an **Interactive AI Chat Assistant (powered by Groq LLaMA 3.3)**, and a **Glassmorphism Dark Theme Dashboard UI**.

---

## 📐 System Workflow Architecture

```mermaid
flowchart TD
    subgraph Phase1["Phase 1: Classical Data Preparation"]
        A[Data Acquisition<br/>ethereum_fraud.csv] --> B[Feature Engineering<br/>7 Transaction Attributes]
        B --> C[Dimensionality Reduction<br/>StandardScaler + 2D PCA]
    end

    subgraph Phase2["Phase 2: Quantum Processing & Benchmarking"]
        C --> D[Quantum Encoding<br/>PennyLane 2-Qubit AngleEmbedding]
        D --> E[QSVM Model Training<br/>Quantum State Fidelity Kernel]
        C --> F[Classical Baseline<br/>Random Forest Classifier]
        E --> G[Comparative Benchmarking<br/>Accuracy vs Recall Metrics]
        F --> G
    end

    subgraph Phase3["Phase 3: Web Platform & AI Assistant"]
        G --> H[Flask REST API Server<br/>app.py - 8 Endpoints]
        H --> I[Glassmorphism UI Dashboard<br/>Single-Page Application]
        H --> J[Groq LLaMA 3.3 Assistant<br/>Live Project Telemetry Context]
    end
```

---

## 🌟 Features & Highlights

- **PennyLane Quantum Kernel SVM (QSVM)**:
  - Quantum feature encoding using 2-qubit `AngleEmbedding` with $R_y$ rotations.
  - Quantum kernel matrix computation measuring quantum state overlaps $K(x_i, x_j) = |\langle \psi(x_i) | \psi(x_j) \rangle|^2$ on PennyLane's `default.qubit` simulator.
  - Non-linear classification in an exponential Hilbert state space.
  - Dynamic ASCII quantum circuit visualization rendered directly in the UI.

- **Classical Baseline Classifier**:
  - `RandomForestClassifier` trained with an 80/20 train/test split.
  - Evaluates Accuracy, Precision, Recall, and F1 Score.
  - Automatic generation of Confusion Matrix heatmaps and Feature Importance rankings.

- **Data Preprocessing & Dimensionality Reduction**:
  - Automated missing value removal (`dropna`), duplicate clearing (`drop_duplicates`), and `StandardScaler` feature normalization.
  - 2D Principal Component Analysis (PCA) to project high-dimensional transaction features into a 2D cluster space.
  - Generates scatter plots distinguishing normal vs. fraudulent clusters.

- **Flask REST API (8 Endpoints)**:
  - `/upload` — Upload custom CSV datasets.
  - `/analyze` — Compute blockchain dataset metrics & correlation matrix.
  - `/preprocess` — Clean data, apply scaling, and compute PCA.
  - `/train/classical` — Train Random Forest baseline & metrics.
  - `/train/quantum` — Execute PennyLane Quantum Kernel SVM & quantum circuit.
  - `/predict` — Classify individual transactions (*Legitimate* vs *Fraudulent*) with confidence scores.
  - `/results` — Aggregated benchmark comparison matrix & visual graph gallery.
  - `/chat` — Interactive AI Chat Assistant queries.

- **Groq LLaMA 3.3 AI Assistant**:
  - Integrated context-aware AI Assistant powered by Groq's `llama-3.3-70b-versatile` API.
  - Dynamically synthesizes live project telemetry (dataset size, fraud rate, model accuracy).
  - Open-ended Q&A regarding Ethereum transactions, gas fees, smart contract exploits, quantum Hilbert space, and custom dataset uploads.

- **Glassmorphism Dark Theme Dashboard UI**:
  - Built with modern Vanilla CSS, Inter typography, FontAwesome icons, and Chart.js.
  - 8 single-page tabs: Overview, Blockchain Analysis, Preprocessing, Classical Model, Quantum Model, Predict Transaction, Results & Comparison, and AI Assistant.
  - Real-time Chart.js volume bar charts and fraud distribution pie charts.
  - Interactive pipeline flow navigation shortcuts and toast notification system.

---

## 🛠️ Project Structure

```text
qml_blockchain_analysis/
├── app.py                     # Flask web server & 8 REST API endpoints
├── ethereum_fraud.csv         # Labeled Ethereum transaction dataset (~9,841 records)
├── requirements.txt           # Project dependencies (Flask, PennyLane, Scikit-learn, etc.)
├── .gitignore                 # Excluded environments and temporary caches
├── README.md                  # Detailed project documentation
├── ml/
│   ├── __init__.py            # Python package initializer
│   ├── analysis.py            # Dataset statistical analysis & heatmap generation
│   ├── assistant.py           # Groq LLaMA 3.3 AI Assistant & reasoning engine
│   ├── classical.py           # Random Forest classifier & metric generation
│   ├── preprocess.py          # Data cleaning, StandardScaler, & 2D PCA reduction
│   └── quantum_model.py       # PennyLane Quantum Kernel SVM & circuit visualization
├── static/
│   ├── script.js              # SPA navigation, async API client, & Chart.js logic
│   ├── style.css              # Glassmorphism Dark Theme design system
│   └── graphs/                # Generated visual graph images (.png)
│       ├── classical_cm.png
│       ├── correlation_heatmap.png
│       ├── feature_importance.png
│       ├── fraud_distribution.png
│       ├── model_comparison.png
│       ├── pca_scatter.png
│       └── volume_distribution.png
└── templates/
    └── index.html             # Responsive Single-Page Application dashboard UI
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+ installed on your system.
- Git installed.

### 2. Installation & Setup

```bash
# Clone the repository
git clone https://github.com/thanushree2626/Quantum-Machine-Learning-for-Blockchain-Chain-Analysis.git
cd Quantum-Machine-Learning-for-Blockchain-Chain-Analysis

# Create a Python virtual environment
python3 -m venv venv

# Activate the virtual environment
# On macOS / Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install project dependencies
pip install -r requirements.txt
```

### 3. (Optional) Configure Groq API Key
To enable full LLM conversational capabilities in the AI Assistant tab:
```bash
export GROQ_API_KEY="your_groq_api_key_here"
```
*(If no API key is provided, the assistant uses its built-in offline reasoning engine.)*

### 4. Run the Application

```bash
python app.py
```

The Flask server will start with automatic port fallback logic (defaulting to port `5050` or `5051` if occupied).

Open your browser and navigate to:
```text
http://localhost:5050
```

---

## 📊 Benchmark Results

| Model Algorithm | Accuracy (%) | Precision (%) | Recall (%) | F1 Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Classifier (Classical)** | **91.51%** | **83.11%** | **69.26%** | **75.56%** |
| **PennyLane Quantum Kernel SVM (QSVM)** | **56.67%** | **53.57%** | **100.00%** | **69.77%** |

> **Key Insight**: Random Forest achieves higher overall baseline precision on linear features, while the Quantum Kernel SVM maximizes recall ($100\%$), isolating non-linear fraud signatures mapped into quantum Hilbert state space.

---

## 🖼️ Generated Visual Artifacts

| Artifact Description | Visual Graph Output |
| :--- | :--- |
| **Fraud Class Distribution** (`fraud_distribution.png`) | ![Fraud Distribution](static/graphs/fraud_distribution.png) |
| **Feature Correlation Heatmap** (`correlation_heatmap.png`) | ![Correlation Heatmap](static/graphs/correlation_heatmap.png) |
| **2D PCA Scatter Plot** (`pca_scatter.png`) | ![2D PCA Scatter Plot](static/graphs/pca_scatter.png) |
| **Confusion Matrix Heatmap** (`classical_cm.png`) | ![Confusion Matrix](static/graphs/classical_cm.png) |
| **Feature Importance Ranking** (`feature_importance.png`) | ![Feature Importance](static/graphs/feature_importance.png) |
| **Model Comparison Bar Chart** (`model_comparison.png`) | ![Model Comparison](static/graphs/model_comparison.png) |
| **Transaction Volume Trend** (`volume_distribution.png`) | ![Volume Trend](static/graphs/volume_distribution.png) |

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page or submit a pull request.

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).
