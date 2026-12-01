# -*- coding: utf-8 -*-
"""
AAI4001_FinalProject_Group8_fastapi.py

University of Technology, Jamaica
Faculty of Engineering and Computing
AAI4001 – Supervised Machine Learning
Lecturer: Mr. Sheldon H. Gordon
Group Members: Niketa Muschette – 2403103, Anthony Thompson – 2107619
Project Title: Machine Learning for Credit Risk Assessment and Financial Inclusion in Jamaica.

FastAPI backend serving the trained credit risk scoring pipeline
(`AAI4001_FinalProject_Group8_pipeline.joblib`) built from Home Credit Default Risk
(`application_train.csv` and `bureau.csv`).
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

PIPELINE_FILENAME = "AAI4001_FinalProject_Group8_pipeline.joblib"

BAD_TOKENS = {
    "", "nan", "none", "null", "na", "n/a", "xna", "xap",
    "other", "unknown", "unk", "missing", "?", "-", "--",
}


def clean_cell(val: Any) -> Any:
    """Clean string tokens matching notebook preprocessing logic."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, str):
        cleaned = val.strip().lower()
        if cleaned in BAD_TOKENS:
            return np.nan
        return cleaned
    return val


def resolve_pipeline_path() -> Optional[Path]:
    """Locate the serialized pipeline joblib file using relative/env paths."""
    env_path = os.getenv("CREDIT_PIPELINE_PATH")
    candidates: List[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([
        Path(PIPELINE_FILENAME),
        Path("models") / PIPELINE_FILENAME,
        Path("/content/drive/MyDrive") / PIPELINE_FILENAME,
    ])
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


class CreditApplicationInput(BaseModel):
    """Input schema for credit risk scoring (supports core & extended features)."""

    NAME_CONTRACT_TYPE: Optional[str] = Field(default="Cash loans", description="Loan contract type")
    CODE_GENDER: Optional[str] = Field(default="F", description="Applicant gender")
    FLAG_OWN_CAR: Optional[str] = Field(default="N", description="Owns a car (Y/N)")
    FLAG_OWN_REALTY: Optional[str] = Field(default="Y", description="Owns realty/property (Y/N)")
    CNT_CHILDREN: Optional[float] = Field(default=0.0, ge=0, description="Number of children")
    CNT_FAM_MEMBERS: Optional[float] = Field(default=2.0, ge=1, description="Family member count")

    AMT_INCOME_TOTAL: Optional[float] = Field(default=153532.5, gt=0, description="Total annual income")
    AMT_CREDIT: Optional[float] = Field(default=518251.8, gt=0, description="Credit amount of the loan")
    AMT_ANNUITY: Optional[float] = Field(default=27662.7, ge=0, description="Loan annuity payment")
    AMT_GOODS_PRICE: Optional[float] = Field(default=462247.5, ge=0, description="Goods price for consumer loan")

    NAME_TYPE_SUITE: Optional[str] = Field(default="Unaccompanied", description="Who accompanied client")
    NAME_INCOME_TYPE: Optional[str] = Field(default="Working", description="Income source category")
    NAME_EDUCATION_TYPE: Optional[str] = Field(
        default="Secondary / secondary special",
        description="Education level (ordinal feature)",
    )
    NAME_FAMILY_STATUS: Optional[str] = Field(default="Married", description="Family status")
    NAME_HOUSING_TYPE: Optional[str] = Field(default="House / apartment", description="Housing situation")
    OCCUPATION_TYPE: Optional[str] = Field(default="Laborers", description="Occupation category")
    ORGANIZATION_TYPE: Optional[str] = Field(default="Business Entity Type 3", description="Organization type")

    REGION_POPULATION_RELATIVE: Optional[float] = Field(default=0.037115, description="Normalized region population")
    REGION_RATING_CLIENT: Optional[int] = Field(default=2, ge=1, le=3, description="Region rating (1-3)")
    REGION_RATING_CLIENT_W_CITY: Optional[int] = Field(default=2, ge=1, le=3, description="Region rating w/ city (1-3)")
    WEEKDAY_APPR_PROCESS_START: Optional[str] = Field(default="MONDAY", description="Application weekday")
    HOUR_APPR_PROCESS_START: Optional[int] = Field(default=12, ge=0, le=23, description="Application hour (0-23)")

    DAYS_BIRTH: Optional[float] = Field(default=-16585.0, description="Age in days (negative)")
    DAYS_EMPLOYED: Optional[float] = Field(default=-5579.0, description="Days employed (negative or 365243 pensioner)")
    DAYS_REGISTRATION: Optional[float] = Field(default=-11717.95, description="Days since registration (negative)")
    DAYS_ID_PUBLISH: Optional[float] = Field(default=-3302.0, description="Days since ID document change (negative)")
    DAYS_LAST_PHONE_CHANGE: Optional[float] = Field(default=-2060.1, description="Days since phone change (negative)")
    OWN_CAR_AGE: Optional[float] = Field(default=None, ge=0, description="Age of applicant car in years")

    EXT_SOURCE_1: Optional[float] = Field(default=0.555693, ge=0.0, le=1.0, description="External credit score 1")
    EXT_SOURCE_2: Optional[float] = Field(default=0.560322, ge=0.0, le=1.0, description="External credit score 2")
    EXT_SOURCE_3: Optional[float] = Field(default=0.548435, ge=0.0, le=1.0, description="External credit score 3")

    OBS_30_CNT_SOCIAL_CIRCLE: Optional[float] = Field(default=1.0, ge=0)
    DEF_30_CNT_SOCIAL_CIRCLE: Optional[float] = Field(default=0.0, ge=0)
    OBS_60_CNT_SOCIAL_CIRCLE: Optional[float] = Field(default=1.0, ge=0)
    DEF_60_CNT_SOCIAL_CIRCLE: Optional[float] = Field(default=0.0, ge=0)

    AMT_REQ_CREDIT_BUREAU_HOUR: Optional[float] = Field(default=0.0, ge=0)
    AMT_REQ_CREDIT_BUREAU_DAY: Optional[float] = Field(default=0.0, ge=0)
    AMT_REQ_CREDIT_BUREAU_WEEK: Optional[float] = Field(default=0.0, ge=0)
    AMT_REQ_CREDIT_BUREAU_MON: Optional[float] = Field(default=0.0, ge=0)
    AMT_REQ_CREDIT_BUREAU_QRT: Optional[float] = Field(default=0.0, ge=0)
    AMT_REQ_CREDIT_BUREAU_YEAR: Optional[float] = Field(default=0.0, ge=0)

    extra_features: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional dictionary of additional application/bureau columns",
    )


class BatchCreditApplicationInput(BaseModel):
    """Batch scoring request containing multiple applicant records."""

    records: List[CreditApplicationInput] = Field(..., min_length=1)


class CreditRiskPredictionResponse(BaseModel):
    """Response schema for a single credit risk assessment."""

    model_mode: str
    default_probability: float = Field(..., description="Probability of TARGET=1 (payment difficulty)")
    repayment_probability: float = Field(..., description="Probability of TARGET=0 (repay as agreed)")
    predicted_target: int = Field(..., description="1 = payment difficulty / default risk, 0 = repay as agreed")
    risk_tier: str
    financial_inclusion_note: str
    key_risk_drivers: List[Dict[str, Any]]
    derived_ratios: Dict[str, Optional[float]]


app = FastAPI(
    title="AAI4001 Credit Risk Assessment & Financial Inclusion API",
    description=(
        "FastAPI service for Machine Learning for Credit Risk Assessment and Financial Inclusion in Jamaica "
        "(UTech Jamaica, AAI4001 Supervised Machine Learning)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_model_if_available() -> Any:
    path = resolve_pipeline_path()
    if path is not None:
        try:
            return joblib.load(path)
        except Exception:
            return None
    return None


PIPELINE_MODEL = _load_model_if_available()


def _expected_raw_columns(pipeline: Any) -> Optional[List[str]]:
    """Extract raw input column names expected by the fitted ColumnTransformer."""
    try:
        prep = pipeline.named_steps.get("prep", pipeline)
        cols: List[str] = []
        for _, _, col_spec in prep.transformers_:
            if col_spec == "drop":
                continue
            if isinstance(col_spec, (list, tuple, pd.Index)):
                cols.extend(list(col_spec))
        return cols if cols else None
    except Exception:
        return None


def _heuristic_default_probability(payload: Dict[str, Any]) -> tuple[float, List[Dict[str, Any]]]:
    """
    Domain-grounded fallback estimator aligned with notebook EDA insights:
    - Lower EXT_SOURCE_1/2/3 substantially increases default risk.
    - Higher credit-to-income or annuity burden increases payment difficulty risk.
    - Delinquencies in social circle (DEF_30/DEF_60) or recent credit inquiries add risk.
    """
    ext_vals = [
        payload.get(k)
        for k in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
        if payload.get(k) is not None and not pd.isna(payload.get(k))
    ]
    mean_ext = float(np.mean(ext_vals)) if ext_vals else 0.55

    income = max(float(payload.get("AMT_INCOME_TOTAL") or 153532.5), 1.0)
    credit = max(float(payload.get("AMT_CREDIT") or 518251.8), 0.0)
    annuity = max(float(payload.get("AMT_ANNUITY") or 27662.7), 0.0)
    def_30 = float(payload.get("DEF_30_CNT_SOCIAL_CIRCLE") or 0.0)
    def_60 = float(payload.get("DEF_60_CNT_SOCIAL_CIRCLE") or 0.0)
    req_year = float(payload.get("AMT_REQ_CREDIT_BUREAU_YEAR") or 0.0)

    credit_to_income = credit / income
    annuity_to_income = annuity / income

    # Log-odds formulation centered around ~8.5% baseline default rate from notebook EDA
    logit = -2.35
    ext_impact = -3.4 * (mean_ext - 0.55)
    cti_impact = 0.22 * max(credit_to_income - 3.3, 0.0)
    ati_impact = 1.6 * max(annuity_to_income - 0.18, 0.0)
    def_impact = 0.45 * (def_30 + def_60) + 0.15 * min(req_year, 6.0)

    logit = logit + ext_impact + cti_impact + ati_impact + def_impact
    prob_default = float(1.0 / (1.0 + np.exp(-np.clip(logit, -12.0, 12.0))))

    drivers = [
        {
            "feature": "EXT_SOURCE_1 / 2 / 3 (Mean)",
            "value": round(mean_ext, 4),
            "direction": "reduces risk" if ext_impact <= 0 else "increases risk",
            "impact_score": round(float(ext_impact), 4),
        },
        {
            "feature": "CREDIT_TO_INCOME",
            "value": round(float(credit_to_income), 4),
            "direction": "increases risk" if cti_impact > 0 else "neutral/low risk",
            "impact_score": round(float(cti_impact), 4),
        },
        {
            "feature": "ANNUITY_TO_INCOME",
            "value": round(float(annuity_to_income), 4),
            "direction": "increases risk" if ati_impact > 0 else "neutral/low risk",
            "impact_score": round(float(ati_impact), 4),
        },
        {
            "feature": "SOCIAL_DEF_30_60 & BUREAU_REQ",
            "value": round(float(def_30 + def_60 + req_year), 2),
            "direction": "increases risk" if def_impact > 0 else "neutral/low risk",
            "impact_score": round(float(def_impact), 4),
        },
    ]
    drivers.sort(key=lambda item: abs(item["impact_score"]), reverse=True)
    return prob_default, drivers


def _prepare_dataframe(app_input: CreditApplicationInput, expected_cols: Optional[List[str]]) -> pd.DataFrame:
    raw = app_input.model_dump(exclude={"extra_features"})
    if app_input.extra_features:
        for k, v in app_input.extra_features.items():
            if k not in ("SK_ID_CURR", "TARGET"):
                raw[k] = v

    cleaned = {k: clean_cell(v) for k, v in raw.items()}
    df_row = pd.DataFrame([cleaned])

    if expected_cols:
        for col in expected_cols:
            if col not in df_row.columns:
                df_row[col] = np.nan
        df_row = df_row[expected_cols]
    return df_row


def _classify_risk(prob_default: float) -> tuple[str, str]:
    if prob_default < 0.25:
        return (
            "Low Risk (Financial Inclusion Eligible)",
            "Strong repayment profile; suitable for standard terms or financial inclusion expansion in Jamaica.",
        )
    if prob_default < 0.50:
        return (
            "Moderate Risk (Guided Review)",
            "Mixed signals or thin credit history; consider right-sized loan principal, financial coaching, or guarantor support.",
        )
    return (
        "High Risk (Enhanced Due Diligence)",
        "Elevated likelihood of payment difficulty (TARGET=1); recommend credit counseling, smaller installment, or manual underwriting.",
    )


def _score_single(app_input: CreditApplicationInput) -> CreditRiskPredictionResponse:
    raw_dict = app_input.model_dump(exclude={"extra_features"})
    income = float(raw_dict.get("AMT_INCOME_TOTAL") or 0.0)
    credit = float(raw_dict.get("AMT_CREDIT") or 0.0)
    annuity = float(raw_dict.get("AMT_ANNUITY") or 0.0)

    derived_ratios = {
        "credit_to_income": round(credit / income, 4) if income > 0 else None,
        "annuity_to_income": round(annuity / income, 4) if income > 0 else None,
    }

    _, drivers = _heuristic_default_probability(raw_dict)

    if PIPELINE_MODEL is not None:
        try:
            expected_cols = _expected_raw_columns(PIPELINE_MODEL)
            df_in = _prepare_dataframe(app_input, expected_cols)
            proba = float(PIPELINE_MODEL.predict_proba(df_in)[:, 1][0])
            pred = int(PIPELINE_MODEL.predict(df_in)[0])
            mode = "serialized_joblib_pipeline"
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Pipeline inference error: {exc}") from exc
    else:
        proba, _ = _heuristic_default_probability(raw_dict)
        pred = int(proba >= 0.50)
        mode = "domain_fallback_estimator"

    tier, note = _classify_risk(proba)
    return CreditRiskPredictionResponse(
        model_mode=mode,
        default_probability=round(proba, 4),
        repayment_probability=round(1.0 - proba, 4),
        predicted_target=pred,
        risk_tier=tier,
        financial_inclusion_note=note,
        key_risk_drivers=drivers,
        derived_ratios=derived_ratios,
    )


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "project": "Machine Learning for Credit Risk Assessment and Financial Inclusion in Jamaica",
        "course": "AAI4001 – Supervised Machine Learning",
        "institution": "University of Technology, Jamaica",
        "lecturer": "Mr. Sheldon H. Gordon",
        "group_members": [
            "Niketa Muschette – 2403103",
            "Anthony Thompson – 2107619",
        ],
        "pipeline_loaded": PIPELINE_MODEL is not None,
        "pipeline_file": PIPELINE_FILENAME,
        "random_state": RANDOM_STATE,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "pipeline_loaded": PIPELINE_MODEL is not None,
        "active_mode": "serialized_joblib_pipeline" if PIPELINE_MODEL is not None else "domain_fallback_estimator",
    }


@app.post("/predict", response_model=CreditRiskPredictionResponse)
def predict(application: CreditApplicationInput) -> CreditRiskPredictionResponse:
    return _score_single(application)


@app.post("/predict/batch", response_model=List[CreditRiskPredictionResponse])
def predict_batch(batch: BatchCreditApplicationInput) -> List[CreditRiskPredictionResponse]:
    return [_score_single(record) for record in batch.records]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("AAI4001_FinalProject_Group8_fastapi:app", host="0.0.0.0", port=8000, reload=True)
