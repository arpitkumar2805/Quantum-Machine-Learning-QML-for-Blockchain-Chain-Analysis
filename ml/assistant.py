import time

import requests

from config import config
from ml.preprocess import get_processed_data
from ml.classical import get_classical_cache
from ml.quantum_model import N_QUBITS, SIMULATOR_LABEL, get_quantum_cache
from services.feature_service import FEATURE_NAMES
from utils import activity_log
from utils.logging import get_logger

logger = get_logger(__name__)

# Groq API key configuration — sourced only from config/environment.
# No hardcoded fallback key: if unset, the assistant runs in offline mode.
GROQ_API_KEY = config.GROQ_API_KEY
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = config.GROQ_MODEL


def _fmt_pct(value):
    return f"{value}%" if value is not None else "not yet computed"


def _fmt_int(value):
    return f"{value:,}" if value is not None else "not yet computed"


def generate_ai_response(user_query):
    query = user_query.strip()
    q_lower = query.lower()

    # 1. Fetch live system context — every value here is either a real
    # computed number or explicitly None ("not yet computed"). Nothing is
    # ever silently replaced with a plausible-looking fake number.
    p_cache = get_processed_data()
    c_cache = get_classical_cache()
    q_cache = get_quantum_cache()

    total_tx = len(p_cache['y']) if p_cache.get('y') is not None else None
    fraud_cases = int((p_cache['y'] == 1).sum()) if p_cache.get('y') is not None else None
    normal_cases = int((p_cache['y'] == 0).sum()) if p_cache.get('y') is not None else None
    fraud_rate = round(fraud_cases / total_tx * 100, 2) if total_tx else None

    cls_metrics = c_cache.get('metrics')
    rf_acc = cls_metrics['accuracy'] if cls_metrics else None
    rf_prec = cls_metrics['precision'] if cls_metrics else None
    rf_rec = cls_metrics['recall'] if cls_metrics else None
    rf_f1 = cls_metrics['f1'] if cls_metrics else None

    q_metrics = q_cache.get('metrics')
    q_acc = q_metrics['accuracy'] if q_metrics else None
    q_prec = q_metrics['precision'] if q_metrics else None
    q_rec = q_metrics['recall'] if q_metrics else None
    q_f1 = q_metrics['f1'] if q_metrics else None

    # 2. Try the Groq-hosted LLM first, grounded in the ACTUAL implementation
    # details (qubit count, device, encoding) so it can't invent plausible
    # but wrong specifics (a real failure mode observed with generic LLM
    # answers about "the quantum circuit").
    if GROQ_API_KEY:
        try:
            system_prompt = (
                f"You are a helpful, versatile, and highly intelligent AI Assistant.\n"
                f"You can answer ANY question on any topic—including general knowledge, world leaders, news, history, science, coding, mathematics, or everyday inquiries.\n\n"
                f"IF (and ONLY IF) the user asks about the 'Live Ethereum Wallet Risk Monitoring / Quantum Kernel Experiment' project, "
                f"quantum machine learning, or dataset metrics, use ONLY this live, real context — do not invent additional technical "
                f"details (qubit counts, gate types, shot counts, algorithms) beyond what is listed here:\n"
                f"- Dataset: ethereum_fraud.csv ({_fmt_int(total_tx)} transactions, {_fmt_int(normal_cases)} legitimate, "
                f"{_fmt_int(fraud_cases)} fraudulent, fraud rate = {fraud_rate}%{'' if fraud_rate is not None else ' (not yet computed)'})\n"
                f"- Features actually used by the models: {', '.join(FEATURE_NAMES)}\n"
                f"- Classical model: RandomForestClassifier (scikit-learn). Accuracy={_fmt_pct(rf_acc)}, "
                f"Precision={_fmt_pct(rf_prec)}, Recall={_fmt_pct(rf_rec)}, F1={_fmt_pct(rf_f1)}.\n"
                f"- Quantum model ('Quantum Kernel Experiment'): a real {N_QUBITS}-qubit AngleEmbedding (Y-rotation) circuit "
                f"executed on PennyLane's `default.qubit` device — {SIMULATOR_LABEL}, shots=None (exact analytic simulation, "
                f"no measurement sampling noise). Kernel value = probability of measuring the all-zero basis state after "
                f"embedding one vector then the adjoint embedding of the other. Trained as an SVC(kernel='precomputed'). "
                f"Accuracy={_fmt_pct(q_acc)}, Precision={_fmt_pct(q_prec)}, Recall={_fmt_pct(q_rec)}, F1={_fmt_pct(q_f1)}.\n"
                f"- IMPORTANT: this quantum model runs on a LOCAL SIMULATOR only. It is never run on real quantum hardware, "
                f"and no quantum computational advantage is claimed anywhere in this project.\n\n"
                f"Formatting Instructions:\n"
                f"- Always give clear, direct, concise, and helpful answers to the user's specific query.\n"
                f"- Use attractive GitHub Markdown formatting, bold highlights, bullet points, and emojis."
            )

            headers = {
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ],
                "temperature": 0.7,
                "max_tokens": 1024
            }

            activity_log.record('groq_assistant', 'request_start', {'model': GROQ_MODEL})
            t0 = time.perf_counter()
            res = requests.post(GROQ_ENDPOINT, json=payload, headers=headers, timeout=10)
            duration_ms = round((time.perf_counter() - t0) * 1000, 1)
            if res.status_code == 200:
                data = res.json()
                activity_log.record('groq_assistant', 'request_success', {'duration_ms': duration_ms})
                return data['choices'][0]['message']['content'].strip()
            else:
                activity_log.record(
                    'groq_assistant', 'request_failed',
                    {'status_code': res.status_code, 'duration_ms': duration_ms}, level='error',
                )
                logger.warning("Groq API returned status %s: %s", res.status_code, res.text)
        except Exception as err:
            activity_log.record('groq_assistant', 'request_failed', {'error': str(err)[:200]}, level='error')
            logger.warning("Groq API call failed: %s", err)
    else:
        activity_log.record('groq_assistant', 'offline_mode', {'reason': 'GROQ_API_KEY not configured'})

    # 3. Offline fallback engine (used only if no API key is configured, or
    # the Groq call failed). Numbers are real-or-explicitly-unknown, never
    # a plausible fake substitute.
    fraud_rate_str = f"{fraud_rate}%" if fraud_rate is not None else "not yet computed"

    if any(k in q_lower for k in ['hello', 'hi', 'hey', 'greetings', 'who are you']):
        return (
            f"👋 **Hello! Welcome to the AI Assistant.**\n\n"
            f"I can help you understand this project's dataset, the classical Random Forest baseline, or the "
            f"experimental Quantum Kernel Experiment (PennyLane local simulator).\n\n"
            f"**Project Telemetry Summary:**\n"
            f"• Total Transactions: **{_fmt_int(total_tx)}** | Fraud Rate: **{fraud_rate_str}**\n"
            f"• Random Forest Accuracy: **{_fmt_pct(rf_acc)}** | Quantum Kernel Recall: **{_fmt_pct(q_rec)}**"
        )

    if any(k in q_lower for k in ['quantum', 'qubit', 'entanglement', 'superposition', 'hilbert', 'pennylane', 'fidelity']):
        return (
            f"⚛️ **Quantum Kernel Experiment — PennyLane Local Simulator:**\n\n"
            f"• **Circuit**: {N_QUBITS}-qubit `AngleEmbedding` (Y-rotation) followed by the adjoint embedding of the second vector.\n"
            f"• **Kernel**: K(x_i, x_j) = |⟨ψ(x_i)|ψ(x_j)⟩|², read off as the probability of measuring the all-zero basis state.\n"
            f"• **Device**: PennyLane `default.qubit`, shots=None (exact analytic simulation, not sampled).\n"
            f"• **This runs on a local simulator only — never real quantum hardware, and no quantum advantage is claimed.**\n"
            f"• **Performance**: Accuracy={_fmt_pct(q_acc)}, Recall={_fmt_pct(q_rec)}."
        )

    # General fallback response
    return (
        f"💡 **Answer for your query \"{query}\":**\n\n"
        f"I received your question, but the AI Assistant's live LLM connection didn't return a response for it. "
        f"Here is what I know for certain about the project:\n\n"
        f"**Project Summary:**\n"
        f"Evaluating **{_fmt_int(total_tx)} Ethereum transactions** ({fraud_rate_str} fraud rate) using a "
        f"**Random Forest baseline** ({_fmt_pct(rf_acc)} accuracy) and a **PennyLane Quantum Kernel Experiment** "
        f"({_fmt_pct(q_rec)} recall, local simulator only)."
    )
