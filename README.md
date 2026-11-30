# 🩺 PIH Risk Predictor: Post-Intubation Hypotension

**A machine-learning tool to predict the risk of post-intubation hypotension (PIH) from routinely available pre-intubation clinical data.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📖 Table of Contents

1. [Overview](#-overview)
2. [Clinical Background](#-clinical-background)
3. [Features](#-features)
4. [Project Structure](#-project-structure)
5. [Installation](#-installation)
6. [Usage](#-usage)
7. [Input Variables](#-input-variables)
8. [Model Details](#-model-details)
9. [Results](#-results)
10. [Limitations](#-limitations)
11. [Disclaimer](#-disclaimer)
12. [Author](#-author)
13. [Citation](#-citation)
14. [License](#-license)

---

## 🔍 Overview

**PIH Risk Predictor** estimates the probability that a patient will develop **hypotension after intubation** using clinical variables available **before** induction and laryngoscopy. It was developed as part of a **fellowship project** to help clinicians anticipate hemodynamic instability and prepare accordingly.

> **Goal:** Identify high-risk patients *before* intubation so that hemodynamic optimisation, drug and dose selection, and vasopressor readiness can be planned in advance.

---

## 🏥 Clinical Background

**Post-intubation hypotension (PIH)**, also called post-induction hypotension, is a common event after induction of anaesthesia and tracheal intubation. It is associated with:

- **Myocardial injury** and **acute kidney injury**
- **Increased postoperative morbidity** and **longer hospital stay**
- **Higher mortality** in critically ill patients

**Working definition used in this project:**

> `<e.g., SBP < 90 mmHg, MAP < 65 mmHg, or > 20–30% fall from baseline within __ minutes of induction / intubation>`

**Setting:** `<operating theatre / ICU / emergency department>`

Contributing mechanisms include loss of sympathetic tone, vasodilation and myocardial depression from induction agents, reduced venous return from positive-pressure ventilation, and pre-existing hypovolaemia.

---

## ✨ Features

- ✅ **Pre-intubation risk prediction** from routine clinical inputs
- ✅ **Probability score** with Low / Moderate / High risk category
- ✅ **Simple interface** (`<command line / web app / notebook>`)
- ✅ **Reproducible pipeline** for data preparation, training and evaluation
- ✅ **Open source** and easy to adapt to local data

---

## 📂 Project Structure

```text
PIH-Risk-predictor/
│
├── data/                 # Dataset(s) (if shareable)
├── notebooks/            # Exploratory analysis and training notebooks
├── models/               # Saved trained model(s)
├── app.py                # Main application / prediction script
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
└── LICENSE
```

---

## ⚙️ Installation

### 1️⃣ Prerequisites

- **Git** → [Download](https://git-scm.com/downloads)
- **Python 3.9 or higher** → [Download](https://www.python.org/downloads/)

Check that both are installed:

```bash
git --version
python --version
```

### 2️⃣ Clone the Repository

**Option A: HTTPS (easiest)**

```bash
git clone https://github.com/ramindrakunwar-blip/PIH-Risk-predictor.git
cd PIH-Risk-predictor
```

**Option B: SSH** (if you have SSH keys set up)

```bash
git clone git@github.com:ramindrakunwar-blip/PIH-Risk-predictor.git
cd PIH-Risk-predictor
```

**Option C: GitHub CLI**

```bash
gh repo clone ramindrakunwar-blip/PIH-Risk-predictor
cd PIH-Risk-predictor
```

**Option D: Download ZIP (no Git needed)**

1. Open the repository page on GitHub.
2. Click the green **Code** button, then **Download ZIP**.
3. Extract the folder and open a terminal inside it.

### 3️⃣ Create a Python Environment

Use **one** of the options below. A separate environment keeps the project's packages from conflicting with others on your computer.

**Option A: `venv` (built into Python)**

*Windows (Command Prompt / PowerShell):*

```bash
python -m venv venv
venv\Scripts\activate
```

*macOS / Linux:*

```bash
python3 -m venv venv
source venv/bin/activate
```

**Option B: Conda (Anaconda / Miniconda)**

```bash
conda create -n pih-env python=3.10 -y
conda activate pih-env
```

When the environment is active, you will see `(venv)` or `(pih-env)` at the start of your terminal line.

### 4️⃣ Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If there is no `requirements.txt`, install the common packages manually:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn joblib jupyter
```

### 5️⃣ (Optional) Use in Jupyter Notebook

```bash
pip install ipykernel
python -m ipykernel install --user --name pih-env --display-name "PIH Predictor"
jupyter notebook
```

### 6️⃣ (Optional) Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com).
2. Choose **File → Open notebook → GitHub**.
3. Paste: `ramindrakunwar-blip/PIH-Risk-predictor`
4. Select the notebook and run it.

---

## 🚀 Usage

**Run the application:**

```bash
python app.py
```

**If it is a Streamlit app:**

```bash
pip install streamlit
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

**Use the trained model in Python:**

```python
import joblib
import pandas as pd

model = joblib.load("models/model.pkl")

patient = pd.DataFrame([{
    "age": 65,
    "asa_class": 3,
    "baseline_sbp": 128,
    "baseline_map": 92,
    "heart_rate": 88,
    "hypertension": 1,
    "diabetes": 0,
    "induction_agent_dose_mg_kg": 2.0
}])

risk = model.predict_proba(patient)[0][1]
print(f"Predicted post-intubation hypotension risk: {risk:.1%}")
```

---

## 🧾 Input Variables

| Section | Variable | Type | Required |
|---|---|---|---|
| **1. Patient and vital signs** | **Age** (years) | Numeric | ✅ Yes |
| | **Systolic BP before intubation** (mmHg) | Numeric | ✅ Yes |
| **2. Laboratory** | **Lactate** (mmol/L) | Numeric | Optional (leave blank if not measured) |
| **3. Before intubation** | **Catecholamine vasopressor infusion running?** | Unknown / No / Yes | Optional |
| | **Diuretic given in the last 24 hours?** | Unknown / No / Yes | Optional |
| | **Sepsis?** | Unknown / No / Yes | Optional |
| | **Hypovolemic shock?** | Unknown / No / Yes | Optional |
| **4. Indication for intubation** | **Shock** | Checkbox | Optional |
| | **Respiratory failure** | Checkbox | Optional |
| | **Cardiac arrest** | Checkbox | Optional |

> 💡 The model accepts **missing values**: lactate can be left blank and clinical questions can be answered **Unknown**.

---

## 🧠 Model Details

| Item | Details |
|---|---|
| **Model** | Logistic regression (L2 regularisation, C = 0.3) |
| **Version** | 1.0 (frozen 2026-11-29) |
| **Derivation cohort** | US multicentre ICU cohort |
| **Total patients** | 934 |
| **PIH events** | **344 (36.8%)** |
| **Non-PIH** | 590 (63.2%) |
| **Training patients** | 747 (≈80%) |
| **Test patients** | 187 (≈20%) |
| **Test AUROC** | **0.768** (95% CI 0.696–0.834) |
| **Cross-validated AUROC** | **0.72** |
| **Missing data** | Lactate (~29%) and APACHE II (~16%) have the most missing values; the app accepts blank or *Unknown* inputs |
| **External validation** | ❌ Not yet validated in Nepal |

**Outcome definition:** PIH within **30 minutes of intubation**, defined as any of:

- **MAP < 65 mmHg**
- **SBP < 80 mmHg**
- **≥ 40% fall** in blood pressure
- **Starting or increasing a vasopressor**
---


## 👨‍⚕️ Author

**Dr. Ramindra Kunwar**
Fellowship Project: `<Fellowship in Emergency Medicine, Patan Academy of Health Sciences>`
GitHub: [@ramindrakunwar-blip](https://github.com/ramindrakunwar-blip)

---

## 📚 Citation

If you use this work, please cite:

```text
Kunwar R. PIH Risk Predictor: a machine-learning tool for predicting
post-intubation hypotension. GitHub repository. 2026.
https://github.com/ramindrakunwar-blip/PIH-Risk-predictor
```

---
