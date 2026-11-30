"""
PIH Risk Calculator: Streamlit web app
Run from the project folder:   streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# Load the frozen model and its information file
# ------------------------------------------------------------
HERE = Path(__file__).parent


@st.cache_resource
def load_model():
    model = joblib.load(HERE / "models" / "final_model.joblib")
    with open(HERE / "models" / "model_metadata.json") as f:
        meta = json.load(f)
    return model, meta


model, meta = load_model()
FEATURES = meta["features"]
TRAIN_RANGE = meta["input_ranges_in_training_data"]

LABELS = {
    "baseline_sbp": "Systolic BP",
    "Age": "Age",
    "lactate": "Lactate",
    "p_catecholamine": "Catecholamine infusion",
    "diuretics": "Diuretic in last 24 h",
    "preintub_sepsis": "Sepsis",
    "preintub_hypovol_shock": "Hypovolemic shock",
    "reason_shock": "Indication: shock",
    "reason_resp_fail": "Indication: respiratory failure",
    "reason_cardiac_arrest": "Indication: cardiac arrest",
}
UNITS = {"baseline_sbp": "mmHg", "Age": "years", "lactate": "mmol/L"}

DISCLAIMER = (
    "This machine learning model is intended for research purposes and prospective clinical "
    "validation. It does not replace clinical judgment or institutional emergency care protocols. "
    "Predictions should not independently guide patient management."
)

# ------------------------------------------------------------
# Page layout
# ------------------------------------------------------------
st.set_page_config(page_title="PIH Risk Calculator", page_icon="🩺", layout="centered")

st.title("Post-Intubation Hypotension Risk")
st.caption(f"Research prediction model · version {meta['model_version']} · {meta['model']}")
st.warning(DISCLAIMER)


def yes_no_unknown(label, key, help_text=None):
    """Radio button returning 1 (Yes), 0 (No) or NaN (Unknown)."""
    choice = st.radio(label, ["Unknown", "No", "Yes"], horizontal=True, key=key, help=help_text)
    return {"Yes": 1, "No": 0, "Unknown": np.nan}[choice]


with st.form("patient_form"):
    st.subheader("1. Patient and vital signs")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years) *", min_value=18, max_value=120, value=None, step=1,
                          placeholder="Required")
    sbp = c2.number_input("Systolic BP before intubation (mmHg) *", min_value=0, max_value=300,
                          value=None, step=1, placeholder="Required")

    st.subheader("2. Laboratory")
    lactate = st.number_input("Lactate (mmol/L)", min_value=0.1, max_value=30.0, value=None,
                              step=0.1, format="%.1f",
                              placeholder="Leave blank if not measured")

    st.subheader("3. Before intubation")
    catecholamine = yes_no_unknown(
        "Catecholamine vasopressor infusion running?", "cat",
        "For example noradrenaline, adrenaline or dopamine, within 60 minutes before intubation")
    diuretics = yes_no_unknown("Diuretic given in the last 24 hours?", "diu")
    sepsis = yes_no_unknown("Sepsis?", "sep")
    hypovol = yes_no_unknown("Hypovolemic shock?", "hyp")

    st.subheader("4. Indication for intubation")
    st.caption("Tick all that apply.")
    c1, c2, c3 = st.columns(3)
    r_shock = c1.checkbox("Shock")
    r_resp = c2.checkbox("Respiratory failure")
    r_arrest = c3.checkbox("Cardiac arrest")

    st.caption("Fields marked * are required.")
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------
if submitted:
    # 1. Validate the required inputs
    missing_required = [name for name, value in [("Age", age), ("Systolic BP", sbp)] if value is None]
    if missing_required:
        st.error(f"Please enter: {', '.join(missing_required)}.")
        st.stop()

    # 2. Build the input in the exact feature order used during training
    patient = {
        "baseline_sbp": float(sbp),
        "Age": float(age),
        "lactate": np.nan if lactate is None else float(lactate),
        "p_catecholamine": catecholamine,
        "diuretics": diuretics,
        "preintub_sepsis": sepsis,
        "preintub_hypovol_shock": hypovol,
        "reason_shock": int(r_shock),
        "reason_resp_fail": int(r_resp),
        "reason_cardiac_arrest": int(r_arrest),
    }
    X = pd.DataFrame([patient])[FEATURES]

    # 3. Predict with the saved pipeline (it fills in blanks exactly as in training)
    prob = float(model.predict_proba(X)[0, 1])

    unknown = [f for f in FEATURES if pd.isna(patient[f])]
    n_known = len(FEATURES) - len(unknown)

    # 4. Show the result
    st.divider()
    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted PIH probability", f"{prob:.2f}")
    c2.metric("Percentage", f"{prob:.0%}")
    c3.metric("Inputs known", f"{n_known} of {len(FEATURES)}")

    # 5. Warnings
    high_impact_unknown = [f for f in meta["warn_if_unknown_any_of"] if f in unknown]
    if len(unknown) >= meta["warn_if_unknown_at_least"] or high_impact_unknown:
        reasons = []
        if len(unknown) >= meta["warn_if_unknown_at_least"]:
            reasons.append(f"{len(unknown)} inputs are unknown")
        if high_impact_unknown:
            reasons.append("important input(s) unknown: " +
                           ", ".join(LABELS[f] for f in high_impact_unknown))
        st.warning("⚠️ Reduced reliability: " + "; ".join(reasons) + ". Unknown values were "
                   "replaced with the most common value in the training data, so this estimate "
                   "is less accurate than one with complete information.")
    elif unknown:
        st.info("Unknown inputs (filled with typical training values): " +
                ", ".join(LABELS[f] for f in unknown))

    outside = [f for f in ["baseline_sbp", "Age", "lactate"]
               if not pd.isna(patient[f])
               and not (TRAIN_RANGE[f][0] <= patient[f] <= TRAIN_RANGE[f][1])]
    for f in outside:
        lo, hi = TRAIN_RANGE[f]
        st.warning(f"⚠️ {LABELS[f]} ({patient[f]:g} {UNITS[f]}) is outside the range seen in the "
                   f"training data ({lo:g}–{hi:g} {UNITS[f]}). The prediction is less certain.")

    # 6. Explanation: each feature's contribution in this logistic regression
    #    contribution = coefficient × processed value
    #    (numbers are compared with the training average; yes/no with "No")
    processed = model["prep"].transform(X)[0]
    names = [n.split("__")[1] for n in model["prep"].get_feature_names_out()]
    contrib = pd.Series(model["model"].coef_[0] * processed, index=names)
    contrib = contrib.drop(unknown)          # unknown inputs carry no patient information
    contrib = contrib[contrib.abs() > 0.01].sort_values(key=abs, ascending=False)

    with st.expander("What influenced this prediction?", expanded=True):
        if contrib.empty:
            st.write("No entered input moved the risk noticeably away from an average patient.")
        else:
            rows = []
            for f, c in contrib.items():
                value = patient[f]
                if f in UNITS:
                    shown = f"{value:g} {UNITS[f]}"
                else:
                    shown = "Yes" if value == 1 else "No"
                rows.append({"Input": LABELS[f], "Value": shown,
                             "Effect": "↑ increases risk" if c > 0 else "↓ decreases risk"})
            st.table(pd.DataFrame(rows).set_index("Input"))
            st.caption("Ordered from largest to smallest effect. Numerical inputs are compared with "
                       "the average training patient; yes/no inputs with 'No'. Unknown inputs "
                       "are not shown. Associations, not causes.")

with st.sidebar:
    st.header("About this model")
    st.write(f"**Model:** {meta['model']}")
    st.write(f"**Version:** {meta['model_version']} (frozen {meta['created']})")
    st.write(f"**Training patients:** {meta['training_patients']}")
    st.write(f"**Test AUROC:** {meta['test_auroc']} "
             f"(95% CI {meta['test_auroc_95ci'][0]}–{meta['test_auroc_95ci'][1]})")
    st.write(f"**Cross-validated AUROC:** {meta['cv_auroc']}")
    st.caption("Outcome: PIH within 30 minutes of intubation (MAP < 65 mmHg, SBP < 80 mmHg or "
               "≥ 40% fall, or starting/increasing a vasopressor). Derived from a US multicentre "
               "ICU cohort; not yet validated in Nepal.")
