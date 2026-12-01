# -*- coding: utf-8 -*-
"""
AAI4001_FinalProject_Group8_frontend.py

University of Technology, Jamaica
Faculty of Engineering and Computing
AAI4001 – Supervised Machine Learning
Lecturer: Mr. Sheldon H. Gordon
Group Members: Niketa Muschette – 2403103, Anthony Thompson – 2107619
Project Title: Machine Learning for Credit Risk Assessment and Financial Inclusion in Jamaica.

Streamlit user-facing frontend for credit risk scoring and financial inclusion review,
connecting to the FastAPI backend (`AAI4001_FinalProject_Group8_fastapi.py`) with
local fallback if the API server is not running.
"""

import os
from typing import Any, Dict

import numpy as np
import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("CREDIT_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Credit Risk & Financial Inclusion – Jamaica (AAI4001)",
    page_icon="📊",
    layout="wide",
)


def local_fallback_score(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Local scoring fallback when FastAPI server is offline."""
    ext_vals = [
        payload.get(k)
        for k in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
        if payload.get(k) is not None
    ]
    mean_ext = float(np.mean(ext_vals)) if ext_vals else 0.55
    income = max(float(payload.get("AMT_INCOME_TOTAL") or 153532.5), 1.0)
    credit = max(float(payload.get("AMT_CREDIT") or 518251.8), 0.0)
    annuity = max(float(payload.get("AMT_ANNUITY") or 27662.7), 0.0)
    def_total = float(payload.get("DEF_30_CNT_SOCIAL_CIRCLE") or 0.0) + float(
        payload.get("DEF_60_CNT_SOCIAL_CIRCLE") or 0.0
    )
    req_year = float(payload.get("AMT_REQ_CREDIT_BUREAU_YEAR") or 0.0)

    cti = credit / income
    ati = annuity / income
    ext_impact = -3.4 * (mean_ext - 0.55)
    cti_impact = 0.22 * max(cti - 3.3, 0.0)
    ati_impact = 1.6 * max(ati - 0.18, 0.0)
    def_impact = 0.45 * def_total + 0.15 * min(req_year, 6.0)

    logit = -2.35 + ext_impact + cti_impact + ati_impact + def_impact
    proba = float(1.0 / (1.0 + np.exp(-np.clip(logit, -12.0, 12.0))))
    pred = int(proba >= 0.50)

    if proba < 0.25:
        tier = "Low Risk (Financial Inclusion Eligible)"
        note = "Strong repayment profile; suitable for standard terms or financial inclusion expansion in Jamaica."
    elif proba < 0.50:
        tier = "Moderate Risk (Guided Review)"
        note = "Mixed signals or thin credit history; consider right-sized loan principal or financial coaching."
    else:
        tier = "High Risk (Enhanced Due Diligence)"
        note = "Elevated likelihood of payment difficulty (TARGET=1); recommend credit counseling or manual underwriting."

    return {
        "model_mode": "local_streamlit_fallback",
        "default_probability": round(proba, 4),
        "repayment_probability": round(1.0 - proba, 4),
        "predicted_target": pred,
        "risk_tier": tier,
        "financial_inclusion_note": note,
        "derived_ratios": {
            "credit_to_income": round(cti, 4),
            "annuity_to_income": round(ati, 4),
        },
        "key_risk_drivers": [
            {
                "feature": "EXT_SOURCE_1 / 2 / 3 (Mean)",
                "value": round(mean_ext, 4),
                "direction": "reduces risk" if ext_impact <= 0 else "increases risk",
                "impact_score": round(ext_impact, 4),
            },
            {
                "feature": "CREDIT_TO_INCOME",
                "value": round(cti, 4),
                "direction": "increases risk" if cti_impact > 0 else "neutral/low risk",
                "impact_score": round(cti_impact, 4),
            },
            {
                "feature": "ANNUITY_TO_INCOME",
                "value": round(ati, 4),
                "direction": "increases risk" if ati_impact > 0 else "neutral/low risk",
                "impact_score": round(ati_impact, 4),
            },
            {
                "feature": "SOCIAL_DEF_30_60 & BUREAU_REQ",
                "value": round(def_total + req_year, 2),
                "direction": "increases risk" if def_impact > 0 else "neutral/low risk",
                "impact_score": round(def_impact, 4),
            },
        ],
    }


st.title("Machine Learning for Credit Risk Assessment & Financial Inclusion in Jamaica")
st.caption(
    "AAI4001 – Supervised Machine Learning | University of Technology, Jamaica | "
    "Lecturer: Mr. Sheldon H. Gordon | Group: Niketa Muschette (2403103), Anthony Thompson (2107619)"
)

with st.sidebar:
    st.header("System & Model Context")
    api_url = st.text_input("FastAPI Endpoint URL", value=API_BASE_URL)
    st.markdown(
        """
        **Dataset:** `application_train.csv` & `bureau.csv` (Home Credit Default Risk)  
        **Target:** `TARGET = 1` (Payment Difficulty) vs. `TARGET = 0` (Repay as Agreed)  
        **Pipeline:** `AAI4001_FinalProject_Group8_pipeline.joblib` (`random_state=42`)
        """
    )
    if st.button("Check API Health"):
        try:
            resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=3)
            if resp.ok:
                st.success(f"API Connected: {resp.json()}")
            else:
                st.warning(f"API returned status {resp.status_code}")
        except Exception as exc:
            st.info(f"API unreachable ({exc}); local fallback scoring is ready.")

tab_score, tab_overview = st.tabs(["Applicant Risk Assessment", "Project & Methodology Summary"])

with tab_score:
    st.subheader("Enter Loan Applicant & Credit Profile")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Financial & Loan Details**")
        amt_income = st.number_input("AMT_INCOME_TOTAL (Annual Income)", min_value=1000.0, value=153532.5, step=5000.0)
        amt_credit = st.number_input("AMT_CREDIT (Loan Amount)", min_value=1000.0, value=518251.8, step=10000.0)
        amt_annuity = st.number_input("AMT_ANNUITY (Periodic Payment)", min_value=0.0, value=27662.7, step=1000.0)
        amt_goods = st.number_input("AMT_GOODS_PRICE", min_value=0.0, value=462247.5, step=10000.0)
        contract_type = st.selectbox("NAME_CONTRACT_TYPE", ["Cash loans", "Revolving loans"])
        income_type = st.selectbox(
            "NAME_INCOME_TYPE",
            ["Working", "Commercial associate", "Pensioner", "State servant", "Student", "Unemployed"],
        )

    with col2:
        st.markdown("**External Credit Scores & History**")
        ext1 = st.slider("EXT_SOURCE_1", min_value=0.0, max_value=1.0, value=0.5557, step=0.005)
        ext2 = st.slider("EXT_SOURCE_2", min_value=0.0, max_value=1.0, value=0.5603, step=0.005)
        ext3 = st.slider("EXT_SOURCE_3", min_value=0.0, max_value=1.0, value=0.5484, step=0.005)
        def30 = st.number_input("DEF_30_CNT_SOCIAL_CIRCLE", min_value=0.0, max_value=20.0, value=0.0, step=1.0)
        def60 = st.number_input("DEF_60_CNT_SOCIAL_CIRCLE", min_value=0.0, max_value=20.0, value=0.0, step=1.0)
        req_year = st.number_input("AMT_REQ_CREDIT_BUREAU_YEAR", min_value=0.0, max_value=25.0, value=0.0, step=1.0)

    with col3:
        st.markdown("**Applicant & Household Context**")
        education_type = st.selectbox(
            "NAME_EDUCATION_TYPE",
            [
                "Secondary / secondary special",
                "Higher education",
                "Incomplete higher",
                "Lower secondary",
                "Academic degree",
            ],
        )
        family_status = st.selectbox(
            "NAME_FAMILY_STATUS",
            ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
        )
        housing_type = st.selectbox(
            "NAME_HOUSING_TYPE",
            ["House / apartment", "With parents", "Municipal apartment", "Rented apartment", "Office apartment", "Co-op apartment"],
        )
        own_car = st.selectbox("FLAG_OWN_CAR", ["N", "Y"])
        own_realty = st.selectbox("FLAG_OWN_REALTY", ["Y", "N"])
        days_birth = st.number_input("DAYS_BIRTH (negative days)", max_value=-3650, min_value=-30000, value=-16585, step=100)
        days_employed = st.number_input("DAYS_EMPLOYED (negative days or 365243)", min_value=-20000, max_value=400000, value=-5579, step=100)

    payload: Dict[str, Any] = {
        "NAME_CONTRACT_TYPE": contract_type,
        "FLAG_OWN_CAR": own_car,
        "FLAG_OWN_REALTY": own_realty,
        "AMT_INCOME_TOTAL": amt_income,
        "AMT_CREDIT": amt_credit,
        "AMT_ANNUITY": amt_annuity,
        "AMT_GOODS_PRICE": amt_goods,
        "NAME_INCOME_TYPE": income_type,
        "NAME_EDUCATION_TYPE": education_type,
        "NAME_FAMILY_STATUS": family_status,
        "NAME_HOUSING_TYPE": housing_type,
        "DAYS_BIRTH": days_birth,
        "DAYS_EMPLOYED": days_employed,
        "EXT_SOURCE_1": ext1,
        "EXT_SOURCE_2": ext2,
        "EXT_SOURCE_3": ext3,
        "DEF_30_CNT_SOCIAL_CIRCLE": def30,
        "DEF_60_CNT_SOCIAL_CIRCLE": def60,
        "AMT_REQ_CREDIT_BUREAU_YEAR": req_year,
    }

    if st.button("Evaluate Credit Risk", type="primary"):
        result: Dict[str, Any]
        try:
            response = requests.post(f"{api_url.rstrip('/')}/predict", json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()
        except Exception as exc:
            st.warning(f"Could not reach FastAPI backend ({exc}). Using local fallback calculation.")
            result = local_fallback_score(payload)

        m1, m2, m3 = st.columns(3)
        m1.metric("Default Probability (TARGET = 1)", f"{result['default_probability'] * 100:.2f}%")
        m2.metric("Repayment Probability (TARGET = 0)", f"{result['repayment_probability'] * 100:.2f}%")
        m3.metric("Predicted Class", str(result["predicted_target"]))

        st.markdown(f"**Risk Tier:** {result['risk_tier']}")
        st.info(result["financial_inclusion_note"])

        ratios = result.get("derived_ratios", {})
        r1, r2 = st.columns(2)
        r1.metric("Credit-to-Income Ratio", ratios.get("credit_to_income"))
        r2.metric("Annuity-to-Income Ratio", ratios.get("annuity_to_income"))

        drivers = result.get("key_risk_drivers", [])
        if drivers:
            st.markdown("**Key Risk & Inclusion Drivers**")
            st.dataframe(pd.DataFrame(drivers), use_container_width=True)

with tab_overview:
    st.markdown(
        """
        ### Problem Statement & Jamaican Financial Inclusion Context
        This application supports binary credit risk classification (`TARGET = 1` for payment difficulties vs.
        `TARGET = 0` for timely repayment) for commercial banks, credit unions, and microfinance institutions
        in Jamaica and the wider Caribbean.

        ### Pipeline & Modeling Highlights
        * **Data Integration & Cleaning:** Merges `application_train.csv` and `bureau.csv` (left join), normalizes missing/invalid string tokens (`XNA`, `XAP`, `N/A`, etc.), drops sparse columns above the 70% missingness threshold, and preserves legitimate high-value outliers.
        * **Leakage-Free Preprocessing & Imbalance Handling:** Uses an 80/20 stratified split (`random_state=42`), median numeric imputation with `StandardScaler`, ordinal encoding for `NAME_EDUCATION_TYPE`, one-hot encoding for nominal features (`handle_unknown="ignore"`), and `SMOTE` inside cross-validation folds.
        * **Model Exploration & Tuning:** Evaluates `LogisticRegression`, `RandomForest`, and `XGBoost` via 5-fold stratified cross-validation prioritizing PR-AUC (`average_precision`), followed by `RandomizedSearchCV` (`n_iter=8`, `random_state=42`) and SHAP interpretability.
        """
    )
