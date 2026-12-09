import json
from pathlib import Path
import pandas as pd
import streamlit as st
from src.config import EVAL_DIR, MODEL_DIR, GEO_DIR, DATA_REPORT_PATH, GEO_META_PATH


@st.cache_data(show_spinner=False)
def load_json_file(path: Path) -> dict:
    if not path.exists():
        st.warning(f"JSON artifact is missing: {path}")
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            st.error(f"Expected a JSON object in {path}, got {type(data).__name__}.")
            return {}
        return data
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        st.error(f"Could not read JSON artifact {path}: {exc}")
        return {}


@st.cache_data(show_spinner=False)
def load_csv_safe(folder: Path, filename: str) -> pd.DataFrame:
    path = folder / filename
    if not path.exists():
        st.warning(f"CSV artifact is missing: {path}")
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.error(f"Could not read CSV artifact {path}: {exc}")
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_html_map(filename: str) -> str:
    path = GEO_DIR / filename
    if not path.exists():
        st.warning(f"Folium map artifact is missing: {path}")
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        st.error(f"Could not read Folium map artifact {path}: {exc}")
        return ""


def get_all_artifacts() -> dict:
    hospitals_df = load_csv_safe(GEO_DIR, "hospitals.csv").drop(columns=["beds"], errors="ignore")
    if "emergency" in hospitals_df.columns:
        hospitals_df["emergency"] = hospitals_df["emergency"].fillna("Unspecified")

    hospital_recs_df = load_csv_safe(GEO_DIR, "hospital_recommendations.csv").drop(columns=["beds"], errors="ignore")
    if "emergency" in hospital_recs_df.columns:
        hospital_recs_df["emergency"] = hospital_recs_df["emergency"].fillna("Unspecified")

    return {
        "data_report": load_json_file(DATA_REPORT_PATH),
        "geo_meta": load_json_file(GEO_META_PATH),
        "kpis": load_csv_safe(EVAL_DIR, "kpis.csv"),
        "final_test": load_csv_safe(EVAL_DIR, "final_test_results.csv"),
        "model_checks": load_csv_safe(EVAL_DIR, "model_checks.csv"),
        "model_comparison": load_csv_safe(EVAL_DIR, "model_comparison.csv"),
        "error_borough": load_csv_safe(EVAL_DIR, "error_by_borough.csv"),
        "error_time": load_csv_safe(EVAL_DIR, "error_by_time_of_day.csv"),
        "feature_importance": load_csv_safe(MODEL_DIR, "forest_feature_importance.csv"),
        "xgb_tuning": load_csv_safe(MODEL_DIR, "xgboost_tuning_results.csv"),
        "hotspots": load_csv_safe(GEO_DIR, "accident_hotspots.csv"),
        "high_risk": load_csv_safe(GEO_DIR, "high_risk_areas.csv"),
        "risk_summary": load_csv_safe(GEO_DIR, "risk_summary.csv"),
        "hospitals": hospitals_df,
        "hospital_recs": hospital_recs_df,
        "emergency_routes": load_csv_safe(GEO_DIR, "emergency_routes.csv"),
        "charts": sorted(EVAL_DIR.glob("chart_*.png")) if EVAL_DIR.exists() else [],
    }