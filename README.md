# 🛡️ ToxScan AI

<div align="center">
  
**Interpretable Multi-Task Drug Toxicity Prediction & Toxicophore Identification**

[![Python 3.9](https://img.shields.io/badge/Python-3.9-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28.0-FF4B4B.svg)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.0-yellow.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.42.1-pink.svg)](https://shap.readthedocs.io/)
[![RDKit](https://img.shields.io/badge/RDKit-2023.09-green.svg)](https://www.rdkit.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Solution for CodeCure Hackathon - Track A: Drug Toxicity Prediction**

[Features](#-key-features) • [Architecture](#-system-architecture) • [Demo](#-visual-demo) • [Installation](#-installation--setup) • [Philosophy](#-development-philosophy-why-no-notebooks)

</div>

---

## 🎥 Demo Video

See ToxScan AI in action. Watch the full walkthrough of the Single Molecule Analysis and Batch Processing features.

<div align="center">
  <a href="docs/Demo.mp4">
    <img src="docs/demo_single.png" alt="Watch the demo" width="600" style="border-radius: 10px;"/>
  </a>
  <br/>
  <i>Click the image above to watch the demo video (docs/Demo.mp4)</i>
</div>

---

## 🎯 The Problem

Over **90% of clinical drug failures** are attributed to unforeseen toxicity (ADMET). While standard Machine Learning models can predict binary toxicity scores, they act as "black boxes." Medicinal chemists are left asking: *"Why is this toxic? Which part of the molecule do I need to modify?"*

## 💡 Our Solution

**ToxScan AI** bridges the gap between computational prediction and actionable chemical design.

1. **Multi-Task Learning (MTL):** Utilizes a Multi-Task XGBoost architecture to simultaneously predict toxicity across 12 distinct biological pathways (Tox21).
2. **Interpretability Pipeline:** Features a proprietary **SHAP-to-Atom Mapping Pipeline** that isolates exact molecular substructures (toxicophores) responsible for toxicity predictions and visually highlights them in red.

---

## ✨ Key Features

### 🧠 For Data Scientists & ML Engineers

- **Multi-Task Learning (MTL):** Predicts 12 Tox21 endpoints (NR-AR, SR-p53, etc.) concurrently.
- **High-Dimensional Feature Space:** 2,058 features combining 1D physicochemical descriptors, 2D ECFP4 topological fingerprints, and ZINC250k drug-likeness outlier Z-scores.
- **Strict MLOps Evaluation:** Implements masked evaluation to handle the ~16% sparsity in Tox21 labels without artificial metric inflation.
- **Vectorized Batch Inference:** Processes thousands of molecules in seconds via matrix-optimized XGBoost, bypassing slow iterative loops.

### 🧪 For Chemists & Pharmacologists

- **Explainable AI (XAI):** No black boxes. Every high-risk prediction is backed by local SHAP explanations.
- **Toxicophore Rendering:** Automatically draws red highlights on the exact atoms driving the toxicity score.
- **Industry-Standard UI:** Single-molecule deep dive mode + High-Throughput Screening (HTS) Batch CSV upload mode.
- **Exportable Safety Reports:** Instantly download aggregated risk tiers and pathway probabilities.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Pipeline [Data Engineering Pipeline]
        A[Raw SMILES Input] --> B[RDKit Validation]
        B --> C[1D Descriptors]
        B --> D[2048-bit ECFP4]
        C --> E[Feature Concatenation]
        D --> E
        F[ZINC250k Stats] --> G[Z-Score Outlier Features]
        G --> E
    end

    subgraph ML_Engine [ML & Interpretability Engine]
        E --> H[Multi-Task XGBoost Ensemble]
        H --> I[12 Toxicity Probabilities]
        I --> J{Risk > Threshold?}
        J -- Yes --> K[Local SHAP Calculation]
        K --> L[Bit-to-Atom Mapping]
        J -- No --> M[Safe Output]
    end

    subgraph Frontend [Streamlit Presentation Layer]
        N[Single Molecule Mode]
        O[Batch CSV Mode]
        P[Plotly Radar Charts]
        Q[RDKit Molecular Renderer]
        
        L --> Q
        M --> Q
        I --> P
        Q --> N
        P --> N
        I --> O
    end

    style Data_Pipeline fill:#f9f9f9,stroke:#333,stroke-width:2px
    style ML_Engine fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px
    style Frontend fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px
```

---

## 📊 Visual Demo

<div align="center">
  <table>
    <tr>
      <td width="50%">
        <img src="docs/demo_single.png" alt="Single Molecule Analysis"/>
        <center><b>Single Molecule Deep-Dive</b><br>Radar charts for 12 pathways + Risk Tier scoring.</center>
      </td>
      <td width="50%">
        <img src="docs/demo_batch.png" alt="Batch Processing Mode"/>
        <center><b>High-Throughput Screening</b><br>Vectorized CSV processing & downloadable reports.</center>
      </td>
    </tr>
  </table>
</div>

---

## 🧠 Development Philosophy: Why No Notebooks?

You will notice this repository contains **zero Jupyter Notebooks**. This was a deliberate architectural decision to ensure production-readiness and code integrity. Here is exactly why we skipped them, and why it saved us from disaster on Day 4.

### 🚨 1. Avoiding the "Notebook Trap"

Notebooks are incredible for EDA, but they suffer from **hidden state** corrupting variables. By using standalone scripts, we guaranteed 100% reproducibility.

### 🔗 2. Importability

Streamlit (`app.py`) cannot easily import from `.ipynb`. Modular scripts allowed us to keep the code-base clean with simple imports like `from src.inference_engine import get_engine`.

### 🧪 3. MLOps & Automated Testing

Industry-standard `pytest` suites cannot effectively test notebooks. Our script-based structure allowed us to automatically verify the 2,058-column feature matrix for alignment.

### 🔄 4. Production Readiness

Notebooks don't run in Docker or AWS Lambda environments. We treated this as a micro-service deployment from Day 1.

> **The Takeaway:** By skipping notebooks, we traded 15 minutes of convenience for hours of avoided debugging.

---

## ⚙️ Installation & Setup

ToxScan AI requires binary dependencies for cheminformatics. You **must** use Conda to install RDKit before installing Python libraries.

```bash
# 1. Clone the repository
git clone https://github.com/your-username/toxscan-ai.git
cd toxscan-ai

# 2. Create Conda environment and install RDKit
conda create -n toxscan python=3.9 -y
conda activate toxscan
conda install -c conda-forge rdkit -y

# 3. Install Python dependencies
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

---

## 📈 Model Performance

| Architecture | Features Used | Mean AUC-ROC | Inference Time | Use Case |
| :--- | :--- | :--- | :--- | :--- |
| Baseline RF | 8 (1D Only) | 0.8101 | ~5ms | Quick baseline testing |
| **Final XGBoost** | **2,058 (1D + ECFP4 + ZINC)** | **0.8175** | **~12ms** | **Production Screening** |

**The Production Trade-off:** While Deep Graph Neural Networks (GNNs) can achieve ~0.85 AUC on Tox21, they require GPU compute. We optimized XGBoost to achieve near-SOTA performance while maintaining **CPU-only, sub-15ms inference**—critical for real-time interactive UI.

---

## 📂 Project Structure

```text
toxscan-ai/
│
├── data/                       # Data assets (Git-ignored)
│   ├── cleaned_tox21.csv
│   ├── features_tox21.csv
│   └── zinc_stats.json
│
├── docs/                       # Media & Screenshots
│   ├── demo_single.png
│   ├── demo_batch.png
│   ├── demo_toxicophore.png
│   ├── Demo.mp4
│   └── diagram.svg
│
├── models/                     # Serialized ML artifacts
│   ├── xgb_multi_task_v1.pkl
│   ├── feature_columns.pkl
│   └── baseline_rf_v1.pkl
│
├── outputs/                    # Predictive reports & metrics
│   ├── baseline_results.pkl
│   └── feature_importance.csv
│
├── src/                        # Core Backend Logic
│   ├── data_audit.py
│   ├── feature_engineering.py
│   ├── inference_engine.py
│   ├── report_generator.py
│   ├── shap_analysis.py
│   ├── train.py
│   └── visualization.py
│
├── tests/                      # MLOps integrity tests
│   └── test_mlops_integrity.py 
│
├── app.py                      # Streamlit Frontend
├── requirements.txt            # Python dependencies
├── LICENSE                     # Project License
├── CONTRIBUTING.md             # Contribution guidelines
└── README.md                   # This file
```

---

## 👥 Team & Contributors

This project was built by a team of three for the CodeCure Hackathon.

| Member | Role | Contribution |
| :--- | :--- | :--- |
| **Himesh Laddha** | **Team Lead & ML Engineer** | Model Architecture, Training Pipeline, SHAP Integration, MLOps Strategy. |
| **Ruchir Huchgol** | **Data Engineer** | Pipeline Architecture, Feature Engineering (RDKit), Data Validation, Visualization. |
| **Tushar Talekar** | **Backend & App Developer** | Streamlit UI/UX, Batch Inference Optimization, System Integration, Testing. |

---

<div align="center">
Built with 🧪 and ☕ for the CodeCure Hackathon
</div>
