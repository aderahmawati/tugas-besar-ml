import io
import json
import os
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
)
MODEL_PATH = os.path.join(BASE_DIR, "model_churn.pth")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_PASSTHROUGH = ["SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_PASSTHROUGH + CATEGORICAL_FEATURES
DECISION_THRESHOLD = 0.38

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Backend REST API (FastAPI) — Ade Rahmawati (202343501606)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_pipeline = None
metrics_data = {}
kaggle_df = None


class CustomerInput(BaseModel):
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "Yes"
    Dependents: str = "No"
    tenure: int = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "Yes"
    StreamingMovies: str = "Yes"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 85.5
    TotalCharges: float = 1026.0


def classify_risk(prob: float) -> str:
    if prob >= 0.60:
        return "Tinggi"
    if prob >= DECISION_THRESHOLD:
        return "Sedang"
    return "Rendah"


def generate_recommendations(data: dict, prob: float) -> list[dict]:
    if prob < DECISION_THRESHOLD:
        return [
            {
                "title": "Pertahankan Layanan Standar",
                "detail": "Pelanggan tergolong loyal. Tidak perlu memberikan diskon agresif agar margin tetap terjaga.",
                "priority": "Low",
            }
        ]

    recs = []
    if data.get("Contract") == "Month-to-month":
        recs.append(
            {
                "title": "Tawarkan Upgrade Kontrak 1–2 Tahun",
                "detail": "Berikan diskon 15% selama 6 bulan pertama jika bersedia beralih dari kontrak bulanan ke kontrak tahunan.",
                "priority": "High",
            }
        )
    if data.get("InternetService") == "Fiber optic" and data.get("TechSupport") == "No":
        recs.append(
            {
                "title": "Gratis Trial TechSupport & OnlineSecurity",
                "detail": "Pengguna Fiber optic tanpa TechSupport berisiko tinggi churn. Berikan add-on TechSupport gratis 3 bulan.",
                "priority": "High",
            }
        )
    if data.get("PaymentMethod") == "Electronic check":
        recs.append(
            {
                "title": "Insentif Auto-Pay",
                "detail": "Berikan potongan tagihan Rp 75.000/bulan selama 3 bulan untuk berpindah ke pembayaran otomatis (Credit Card / Bank Transfer).",
                "priority": "Medium",
            }
        )
    if float(data.get("tenure", 0)) < 12 and float(data.get("MonthlyCharges", 0)) > 70:
        recs.append(
            {
                "title": "Customer Care Onboarding Check-in",
                "detail": "Pelanggan baru dengan tagihan tinggi. Lakukan panggilan proaktif untuk memastikan kualitas layanan & tawarkan paket yang lebih sesuai.",
                "priority": "High",
            }
        )
    if not recs:
        recs.append(
            {
                "title": "Program Voucher Loyalitas Personal",
                "detail": "Kirimkan penawaran retensi khusus melalui email/WhatsApp sebelum siklus tagihan berikutnya.",
                "priority": "Medium",
            }
        )
    return recs


@app.on_event("startup")
def load_artifacts():
    global model_pipeline, metrics_data, kaggle_df
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Run train_model.py first.")
    model_pipeline = joblib.load(MODEL_PATH)

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)

    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
        probs = model_pipeline.predict_proba(df[ALL_FEATURES])[:, 1]
        df["churn_probability"] = [round(float(p), 4) for p in probs]
        df["risk_level"] = [classify_risk(float(p)) for p in probs]
        df["predicted_churn"] = [bool(p >= DECISION_THRESHOLD) for p in probs]
        kaggle_df = df


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model_pipeline is not None,
        "kaggle_rows_loaded": len(kaggle_df) if kaggle_df is not None else 0,
        "decision_threshold": DECISION_THRESHOLD,
    }


@app.get("/metrics")
def get_metrics():
    if not metrics_data:
        raise HTTPException(status_code=404, detail="Metrics not available.")
    if kaggle_df is not None:
        risk_counts = kaggle_df["risk_level"].value_counts().to_dict()
        metrics_data["live_risk_distribution"] = {
            "Tinggi": int(risk_counts.get("Tinggi", 0)),
            "Sedang": int(risk_counts.get("Sedang", 0)),
            "Rendah": int(risk_counts.get("Rendah", 0)),
        }
    return metrics_data


@app.get("/customers")
def get_kaggle_customers(
    page: int = Query(1, ge=1),
    page_size: int = Query(15, ge=1, le=100),
    search: Optional[str] = None,
    risk_level: Optional[str] = None,
    contract: Optional[str] = None,
):
    if kaggle_df is None:
        raise HTTPException(status_code=404, detail="Kaggle dataset not loaded.")

    filtered = kaggle_df
    if search:
        filtered = filtered[
            filtered["customerID"].str.contains(search, case=False, na=False)
        ]
    if risk_level and risk_level != "Semua":
        filtered = filtered[filtered["risk_level"] == risk_level]
    if contract and contract != "Semua":
        filtered = filtered[filtered["Contract"] == contract]

    total = len(filtered)
    start = (page - 1) * page_size
    end = start + page_size
    records = filtered.iloc[start:end].to_dict(orient="records")

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": records,
    }


@app.post("/predict")
def predict_single(customer: CustomerInput):
    if model_pipeline is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    payload = customer.model_dump()
    # Otomatis normalisasi jika input diberikan dalam skala Rupiah (> 1000)
    if float(payload.get("MonthlyCharges", 0)) > 1000:
        payload["MonthlyCharges"] = float(payload["MonthlyCharges"]) / 15000.0
    if float(payload.get("TotalCharges", 0)) > 10000:
        payload["TotalCharges"] = float(payload["TotalCharges"]) / 15000.0

    df_in = pd.DataFrame([payload])[ALL_FEATURES]
    prob = float(model_pipeline.predict_proba(df_in)[0, 1])
    risk = classify_risk(prob)
    will_churn = prob >= DECISION_THRESHOLD

    return {
        "churn_probability": round(prob, 4),
        "churn_percentage": round(prob * 100, 1),
        "predicted_churn": will_churn,
        "risk_level": risk,
        "threshold_used": DECISION_THRESHOLD,
        "recommendations": generate_recommendations(payload, prob),
    }


@app.post("/batch-predict")
async def predict_batch(file: UploadFile = File(...)):
    if model_pipeline is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal membaca CSV: {exc}")

    missing_cols = [c for c in ALL_FEATURES if c not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail=f"Kolom wajib tidak ditemukan di CSV: {', '.join(missing_cols)}",
        )

    df_clean = df.copy()
    df_clean["TotalCharges"] = pd.to_numeric(
        df_clean["TotalCharges"], errors="coerce"
    ).fillna(0.0)
    df_clean["SeniorCitizen"] = pd.to_numeric(
        df_clean["SeniorCitizen"], errors="coerce"
    ).fillna(0).astype(int)

    probs = model_pipeline.predict_proba(df_clean[ALL_FEATURES])[:, 1]
    results = []
    for idx, p in enumerate(probs):
        p_val = float(p)
        cid = str(df.iloc[idx]["customerID"]) if "customerID" in df.columns else f"ROW-{idx+1}"
        results.append(
            {
                "customerID": cid,
                "tenure": int(df_clean.iloc[idx]["tenure"]),
                "Contract": str(df_clean.iloc[idx]["Contract"]),
                "MonthlyCharges": float(df_clean.iloc[idx]["MonthlyCharges"]),
                "churn_probability": round(p_val, 4),
                "churn_percentage": round(p_val * 100, 1),
                "risk_level": classify_risk(p_val),
                "predicted_churn": bool(p_val >= DECISION_THRESHOLD),
            }
        )

    high_risk = sum(1 for r in results if r["risk_level"] == "Tinggi")
    med_risk = sum(1 for r in results if r["risk_level"] == "Sedang")
    low_risk = sum(1 for r in results if r["risk_level"] == "Rendah")

    return {
        "total_processed": len(results),
        "summary": {
            "Tinggi": high_risk,
            "Sedang": med_risk,
            "Rendah": low_risk,
            "predicted_churn_count": high_risk + med_risk,
        },
        "results": results[:200],
    }
