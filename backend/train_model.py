import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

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


def load_and_clean_data(path: str):
    df = pd.read_csv(path)
    total_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_total_charges = int(df["TotalCharges"].isna().sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    y = (df["Churn"] == "Yes").astype(int)
    X = df[ALL_FEATURES].copy()

    stats = {
        "total_rows": total_rows,
        "num_features": len(df.columns),
        "duplicate_rows": duplicate_rows,
        "churn_count": int(y.sum()),
        "retained_count": int((y == 0).sum()),
        "churn_rate": round(float(y.mean() * 100), 2),
        "missing_total_charges_fixed": missing_total_charges,
    }
    return X, y, stats


def evaluate_predictions(y_true, y_prob, threshold=0.50):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def classify_fit_status(train_auc: float, test_auc: float) -> str:
    gap = train_auc - test_auc
    if train_auc < 0.75 and test_auc < 0.75:
        return "Underfit"
    if gap > 0.05:
        return "Overfit"
    return "Goodfit"


def assess_model(name, estimator, X_train_proc, y_train, X_test_proc, y_test, cv):
    pipe = ImbPipeline([("smote", SMOTE(random_state=42)), ("clf", estimator)])
    cv_scores = cross_val_score(
        pipe, X_train_proc, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
    )
    pipe.fit(X_train_proc, y_train)

    train_prob = pipe.predict_proba(X_train_proc)[:, 1]
    test_prob = pipe.predict_proba(X_test_proc)[:, 1]

    train_metrics = evaluate_predictions(y_train, train_prob, threshold=0.50)
    test_metrics = evaluate_predictions(y_test, test_prob, threshold=0.50)

    gap_auc = round(train_metrics["roc_auc"] - test_metrics["roc_auc"], 4)
    gap_acc = round(train_metrics["accuracy"] - test_metrics["accuracy"], 4)
    fit_status = classify_fit_status(train_metrics["roc_auc"], test_metrics["roc_auc"])

    result = {
        **test_metrics,
        "name": name,
        "train_roc_auc": train_metrics["roc_auc"],
        "train_accuracy": train_metrics["accuracy"],
        "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
        "cv_roc_auc_std": round(float(cv_scores.std()), 4),
        "auc_gap": gap_auc,
        "acc_gap": gap_acc,
        "fit_status": fit_status,
    }
    return result, pipe.named_steps["clf"], test_prob, train_prob


def main():
    X, y, dataset_stats = load_and_clean_data(DATA_PATH)

    # Strict Stratified Train-Test Split BEFORE preprocessing or SMOTE
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_PASSTHROUGH),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    dataset_stats["encoded_feature_count"] = int(X_train_proc.shape[1])
    dataset_stats["train_rows"] = int(len(X_train))
    dataset_stats["test_rows"] = int(len(X_test))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ==========================================================
    # 1. BASELINE MODELS (SEBELUM TUNING - DEFAULT PARAMETER)
    # ==========================================================
    baseline_specs = {
        "Logistic Regression (Default)": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Random Forest (Default)": RandomForestClassifier(
            random_state=42, n_jobs=-1
        ),
        "XGBoost (Default)": XGBClassifier(
            eval_metric="logloss", random_state=42
        ),
    }

    baseline_results = []
    for name, est in baseline_specs.items():
        res, _, _, _ = assess_model(
            name, est, X_train_proc, y_train, X_test_proc, y_test, cv
        )
        baseline_results.append(res)

    # ==========================================================
    # 2. HYPERPARAMETER TUNING MASING-MASING ALGORITMA
    # ==========================================================
    # A. Logistic Regression Tuning (GridSearchCV)
    lr_pipe = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    lr_grid = {
        "clf__C": [0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "clf__solver": ["lbfgs", "liblinear"],
    }
    lr_search = GridSearchCV(
        lr_pipe, lr_grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=True
    )
    lr_search.fit(X_train_proc, y_train)
    best_lr_params = {k.replace("clf__", ""): v for k, v in lr_search.best_params_.items()}

    # B. Random Forest Tuning (RandomizedSearchCV)
    rf_pipe = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),
    ])
    rf_dist = {
        "clf__n_estimators": [150, 200, 300],
        "clf__max_depth": [5, 6, 8, 10],
        "clf__min_samples_split": [10, 15, 20],
        "clf__min_samples_leaf": [4, 6, 8, 10],
        "clf__max_features": ["sqrt", "log2"],
    }
    rf_search = RandomizedSearchCV(
        rf_pipe,
        rf_dist,
        n_iter=20,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        random_state=42,
        refit=True,
    )
    rf_search.fit(X_train_proc, y_train)
    best_rf_params = {k.replace("clf__", ""): v for k, v in rf_search.best_params_.items()}

    # C. XGBoost Tuning (RandomizedSearchCV)
    xgb_pipe = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("clf", XGBClassifier(eval_metric="logloss", random_state=42)),
    ])
    xgb_dist = {
        "clf__n_estimators": [100, 150, 200, 250],
        "clf__max_depth": [2, 3, 4],
        "clf__learning_rate": [0.02, 0.03, 0.05, 0.08],
        "clf__subsample": [0.7, 0.8, 0.9],
        "clf__colsample_bytree": [0.7, 0.8, 0.9],
        "clf__min_child_weight": [3, 5, 7, 10],
        "clf__reg_alpha": [0.1, 0.5, 1.0, 2.0],
        "clf__reg_lambda": [2.0, 5.0, 10.0],
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        xgb_dist,
        n_iter=25,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        random_state=42,
        refit=True,
    )
    xgb_search.fit(X_train_proc, y_train)
    best_xgb_params = {k.replace("clf__", ""): v for k, v in xgb_search.best_params_.items()}

    # Evaluate Tuned Models on Train & Test + CV
    tuned_specs = [
        ("Logistic Regression (Tuned)", LogisticRegression(max_iter=2000, random_state=42, **best_lr_params), best_lr_params),
        ("Random Forest (Tuned)", RandomForestClassifier(random_state=42, n_jobs=-1, **best_rf_params), best_rf_params),
        ("XGBoost Classifier (Tuned - Champion)", XGBClassifier(eval_metric="logloss", random_state=42, **best_xgb_params), best_xgb_params),
    ]

    tuned_results = []
    fitted_xgb = None
    xgb_prob = None
    xgb_train_prob = None

    for name, est, params in tuned_specs:
        res, fitted_clf, test_prob, train_prob = assess_model(
            name, est, X_train_proc, y_train, X_test_proc, y_test, cv
        )
        res["best_params"] = params
        tuned_results.append(res)
        if "XGBoost" in name:
            fitted_xgb = fitted_clf
            xgb_prob = test_prob
            xgb_train_prob = train_prob

    # Cost-sensitive threshold optimization on Champion Model (Tuned XGBoost)
    xgb_opt_metrics = evaluate_predictions(y_test, xgb_prob, threshold=0.38)
    xgb_opt_train = evaluate_predictions(y_train, xgb_train_prob, threshold=0.38)
    xgb_opt_metrics["name"] = "XGBoost Tuned (Threshold 0.38)"
    xgb_opt_metrics["train_roc_auc"] = xgb_opt_train["roc_auc"]
    xgb_opt_metrics["auc_gap"] = round(xgb_opt_train["roc_auc"] - xgb_opt_metrics["roc_auc"], 4)
    xgb_opt_metrics["fit_status"] = classify_fit_status(
        xgb_opt_train["roc_auc"], xgb_opt_metrics["roc_auc"]
    )

    # Feature importance from Tuned XGBoost
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        fn.replace("num__", "").replace("bin__", "").replace("cat__", "")
        for fn in feature_names
    ]
    importances = fitted_xgb.feature_importances_
    top_indices = np.argsort(importances)[::-1][:10]
    feature_importance = [
        {"feature": clean_names[i], "importance": round(float(importances[i]), 4)}
        for i in top_indices
    ]

    # Bundle preprocessor + tuned XGBoost into single inference Pipeline
    inference_pipeline = Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", fitted_xgb)]
    )
    joblib.dump(inference_pipeline, MODEL_PATH)

    output_metrics = {
        "dataset": dataset_stats,
        "recommended_threshold": 0.38,
        "baseline_models": baseline_results,
        "models": tuned_results,
        "champion_optimized": xgb_opt_metrics,
        "feature_importance": feature_importance,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(output_metrics, f, indent=2)

    print("Saved model to:", MODEL_PATH)
    print("Saved metrics to:", METRICS_PATH)
    print(json.dumps(output_metrics, indent=2))


if __name__ == "__main__":
    main()
