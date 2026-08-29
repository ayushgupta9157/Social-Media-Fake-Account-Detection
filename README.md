<div align="center">

# 🛡️ FakeGuard
### Fake Social Media Profile Detection and Reporting

![Problem Statement](https://img.shields.io/badge/PS%20ID-SIH25175-blue?style=for-the-badge)
![Theme](https://img.shields.io/badge/Theme-Cybersecurity%20%7C%20Trust%20%26%20Safety-critical?style=for-the-badge)
![Category](https://img.shields.io/badge/Category-Software-success?style=for-the-badge)

*A hybrid, multimodal, and explainable pipeline for detecting and reporting fake social media profiles at scale.*

</div>

---

## 📑 Table of Contents

| | | |
|---|---|---|
| [🔍 Overview](#-overview) | [⚙️ Technical Approach](#️-technical-approach) | [📊 Expected Impact](#-expected-impact-before-vs-after) |
| [❗ Problem Understanding](#-problem-understanding) | [🧰 Tech Stack](#-tech-stack) | [🧭 Risk Analysis](#-risk-analysis--what-ifs) |
| [💡 Proposed Solution](#-proposed-solution) | [🏗️ System Architecture](#️-system-architecture) | [🛠️ Mitigation Strategies](#️-strategies-to-overcome-challenges) |
| [✨ Uniqueness](#-uniqueness) | [📈 Feasibility & Viability](#-feasibility-and-viability) | [🔬 Comparison with Existing Solutions](#-comparison-with-existing-solutions) |
| | | [📚 Research & Datasets](#-research--datasets-references) |

---

## 🔍 Overview

> **FakeGuard** identifies fraudulent, bot-driven, or impersonating social media accounts using a **two-tier detection engine** — fast local ML for triage, and deep generative AI for forensic investigation — producing **evidence-backed, auditable reports** instead of an opaque risk score.

---

## ❗ Problem Understanding

| Challenge | Description |
|---|---|
| 🔒 **API Access Barriers** | Restricted APIs, quotas, and rate limits make large-scale profile analysis difficult. |
| 💸 **High AI Cost** | Analyzing every profile with large AI models increases cost and latency. |
| 🎭 **Modern Bot Evasion** | Fake accounts increasingly imitate human-like profiles, defeating simple rules. |
| 🧩 **Fragmented Detection** | Fake signals across metadata, text, engagement, and images are often analyzed separately. |
| ⬛ **Black-Box Decisions** | A simple fake score does not explain *why* a profile is suspicious. |

---

## 💡 Proposed Solution

- 🧬 **Hybrid Detection** — Two-tier ML + AI detection pipeline.
- 🖼️ **Multimodal Analysis** — Metadata + Text + Image signals fused together.
- ⚡ **Intelligent Triage** — Local ML calculates a `P(Fake)` probability score.
- 🔎 **AI Investigation** — Suspicious profiles are escalated to Gemini for forensic analysis.
- 📄 **Evidence-Based Reporting** — Evidence + confidence + recommended action, not just a label.
- 🗄️ **Audit Trail** — Results securely stored for full traceability.

---

## ✨ Uniqueness

<div align="center">

| 🧠 Two-Tier AI | 🖼️ Multimodal | 🔍 Explainable | 💰 Cost-Efficient | 🗂️ Audit-Ready |
|:---:|:---:|:---:|:---:|:---:|
| Fast ML + Deep AI | Text + Image + Profile | Evidence, not just a score | Less AI usage overall | Full detection history |

</div>

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[👤 Profile URL Input] --> B[📥 Profile Data Collection<br/>Bio · Followers · Posts · Image]
    B --> C[🧪 AI Feature Analysis<br/>Metadata + NLP + Image]
    C --> D{Tier 1: Local ML Screening<br/>P(Fake) Score}
    D -->|P(Fake) < 0.65| E[✅ Low Risk<br/>Clean Profile]
    D -->|P(Fake) ≥ 0.65| F[⚠️ Suspicious → Escalate]
    F --> G[🔬 Tier 2: Gemini Forensic Analysis]
    G --> H[📋 Evidence Report<br/>Threat Type · Confidence · Action]
    H --> I[🛡️ Moderation / Reporting<br/>Store & Dispatch]
```

---

## ⚙️ Technical Approach

### Methodology

1. 📥 **Profile Acquisition** — Collect metadata, text, username, engagement & image signals.
2. 🧹 **Data Preprocessing** — Clean & normalize profile data.
3. 🧬 **Feature Extraction** — Extract NLP, semantic & visual features.
4. ⚡ **Hybrid Detection (Tier 1)** — LightGBM / XGBoost performs fake-probability scoring.
5. 🔬 **AI Forensic Analysis (Tier 2)** — Suspicious profiles → **Gemini 2.5 Flash** investigation.

### Implementation Flow

```mermaid
flowchart TD
    A[Input: Profile URL] --> B[Ingestion & Preprocessing<br/>Public Artifacts Collection]
    B --> C[Feature Engineering]
    C --> C1[Metadata Features]
    C --> C2[NLP Features]
    C --> C3[Image Features]
    C1 --> D[Tier-1 ML<br/>LightGBM / XGBoost]
    C2 --> D
    C3 --> D
    D --> E{P(Fake) ≥ 0.65 ?}
    E -->|No| F[✅ Low Risk<br/>Store Result]
    E -->|Yes| G[🔬 Tier-2 AI<br/>Gemini 2.5 Flash]
    G --> H[Forensic Analysis<br/>Evidence + Confidence + Threat Type]
    H --> I[Structured Report]
    I --> J[(Audit Database<br/>PostgreSQL / SQLite)]
```

---

## 🧰 Tech Stack

<div align="center">

| Layer | Technologies |
|---|---|
| 🌐 **Web Ingestion** | `Patchright` · `Playwright` · `HTTPX` |
| 🤖 **AI / ML Layer** | `Python` · `LightGBM` · `XGBoost` · `Scikit-learn` · `Sentence Transformers` · `CLIP (ViT-B/32)` · `Gemini 2.5 Flash` · `ONNX Runtime` |
| 🗄️ **Database & Validation** | `Pydantic` · `PostgreSQL` · `SQLite` · `Audit Logging` |

</div>

---

## 🌟 Why Our Solution is Different

| | |
|---|---|
| 🧬 **Hybrid Detection** | Local ML handles every profile quickly; AI is used only for suspicious cases. |
| 🖼️ **Multimodal Evidence** | Combines metadata + NLP + semantic + image signals instead of one indicator. |
| 🔍 **Explainable Detection** | Provides evidence, confidence, threat type, and reasoning — not just a fake score. |
| 💰 **Cost-Efficient AI** | Tier-1 ML → Tier-2 Gemini reduces unnecessary AI/API usage. |
| 📋 **Actionable Reporting** | Generates a structured forensic dossier for moderation workflows. |

---

## 📈 Feasibility and Viability

- ✅ **Proven Research Base** — Fake profile detection using ML, NLP, and vision signals is well validated in security & HCI studies.
- 🖥️ **Hardware Compatibility** — Runs on standard servers and edge devices with CPU/GPU support.
- 📐 **Scalability** — Modular architecture expandable to multiple platforms and large-scale data.
- 🗂️ **Data Availability** — Public + platform-accessible data usable for training and evaluation.
- 🔌 **Operational Reliability** — Works during communication blackouts; local ML ensures continuous functioning.
- ⚡ **Energy / Resource Efficiency** — Local ML (Tier-1) keeps compute usage low; AI used only when needed.

### 🛡️ Impact on Trust & Safety
- Faster triage before deeper AI analysis
- Lower AI/API load via selective escalation
- Richer evidence from combined metadata + NLP + image signals
- Explainable detection (evidence, confidence, threat type)
- Full auditability with timestamps

### 🧑‍⚖️ Moderation & Operational Benefit
- Structured forensic dossiers for authorized moderation workflows
- Cost-aware, local-first architecture
- Standardized evidence improves review consistency
- Modular design scales across multiple platforms
- Human review remains central to final decisions

### 💹 Economic & Strategic Benefits
- Reduced compute cost by avoiding large AI models for every profile
- Reduced API/token usage via two-tier detection
- Faster clean-path resolution for low-risk profiles
- Easier investigation & auditing via structured, evidence-based reports
- Responsible detection with authorized data collection and human oversight

---

## 📊 Expected Impact (Before vs After)

| Metric | Before FakeGuard | After FakeGuard (Expected) |
|---|:---:|:---:|
| 🎯 Detection Accuracy | 55% | **90%** |
| 🧑‍💻 Manual Review Load | 60% | **20%** |
| ⚠️ False Positive Rate | 30% | **10%** |
| 🕵️ Investigation Quality | 50% | **85%** |

---

## 🧭 Risk Analysis — What Ifs

| # | Scenario | Mitigation |
|:---:|---|---|
| 1️⃣ | **ML misclassifies a profile?** | Multiple signals, confidence scoring, and human review reduce wrong decisions. |
| 2️⃣ | **Platform structure changes?** | Modular ingestion keeps the system adaptable to schema/DOM changes. |
| 3️⃣ | **Attackers imitate human behavior?** | Multimodal signals (metadata + NLP + image) and semantic similarity detect subtle patterns. |
| 4️⃣ | **AI service unavailable?** | Tier-1 ML keeps working; escalation queued and retried once service is restored. |
| 5️⃣ | **Data incomplete or noisy?** | Robust preprocessing and normalization handle missing/noisy data gracefully. |

---

## 🛠️ Strategies to Overcome Challenges

<details>
<summary><b>⚙️ Limited Compute Resources</b></summary>

- **Challenge:** High-compute models may not run efficiently.
- **Strategy:** Use lightweight local ML (LightGBM / XGBoost) for Tier-1 and escalate only high-risk cases to AI.
</details>

<details>
<summary><b>📉 Model Accuracy with Limited Data</b></summary>

- **Challenge:** Limited or imbalanced data reduces accuracy.
- **Strategy:** Use data augmentation, transfer learning, and active learning to improve performance.
</details>

<details>
<summary><b>🤝 Maintaining Trust & Reducing False Alerts</b></summary>

- **Challenge:** Repetitive or noisy responses may create false alerts.
- **Strategy:** Multimodal detection + confidence scoring + human oversight ensures reliable decisions.
</details>

<details>
<summary><b>🔐 Security, Privacy & Responsible Use</b></summary>

- **Challenge:** Misuse of collected profile data.
- **Strategy:** Authorized data collection, data minimization, secure storage, and strict audit logging.
</details>

---

## 🔬 Comparison with Existing Solutions

| Feature | 🟢 FakeGuard (Proposed) | 🔴 Existing Conventional Solutions |
|---|---|---|
| **Methodology** | Multimodal fusion: metadata + NLP + image features | Single-modality: username patterns or text-based methods |
| **Model Assumptions** | Subtle cross-signal behavioral patterns indicate fake profiles | Explicit intent (spam, malicious links) required for classification |
| **Periodicity Handling** | Proactive continuous monitoring over time | Reactive — only responds when reported |
| **Adaptability** | High — adapts to new evasion patterns | Limited — rule-based/static models |
| **Computational Cost** | Cost-efficient two-tier architecture | Higher cost — heavy AI/deep models for all profiles |
| **Performance Metrics** | Risk score + evidence + confidence + threat type | Binary label or anomaly score, no explanation |
| **Data Requirements** | Extensive multimodal data | Task-specific, limited/single-modality data |

---

## 📚 Research & Datasets References

- 📦 **Fake Profile Dataset (Kaggle)** — Real & fake social media profiles
- 📦 **Fake Account Detection Dataset (Kaggle)** — Profile & behavioral features
- 🤖 **Social Media Bot Detection Dataset** — Bot detection using behavior & metadata
- 🖼️ **Profile Image Dataset** — Images for fake-account detection
- 🔤 **BERT / RoBERTa** — Text embeddings & semantic analysis
- 🖇️ **CLIP** — Text–image similarity analysis
- 🌲 **XGBoost** — Gradient boosting for ML detection

**Pipeline:** `Datasets → NLP → Image Analysis → ML Model`

---
