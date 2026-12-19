"""Statistical testing, K-Means segmentation, and ML benchmarking for credit risk."""

from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC_FEATURES = [
    "annual_income_inr",
    "loan_amount_inr",
    "debt_to_income",
    "credit_utilization",
    "credit_history_months",
    "employment_years",
    "late_payments_2yr",
    "savings_balance_inr",
    "loan_to_income",
    "savings_to_loan",
]
CATEGORICAL_FEATURES = ["loan_purpose"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-specific financial ratios."""
    out = df.copy()
    out["loan_to_income"] = (out["loan_amount_inr"] / out["annual_income_inr"]).round(4)
    out["savings_to_loan"] = (out["savings_balance_inr"] / out["loan_amount_inr"]).round(4)
    return out


def run_hypothesis_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run Welch's t-tests and one-way ANOVA to validate statistical risk drivers."""
    defaulters = df[df["defaulted"] == 1]
    non_defaulters = df[df["defaulted"] == 0]

    rows = []
    for col in ["debt_to_income", "credit_utilization", "late_payments_2yr", "loan_to_income"]:
        t_stat, p_val = stats.ttest_ind(defaulters[col], non_defaulters[col], equal_var=False)
        rows.append(
            {
                "test": f"Welch t-test: {col} (Default vs Non-Default)",
                "mean_default": round(float(defaulters[col].mean()), 4),
                "mean_non_default": round(float(non_defaulters[col].mean()), 4),
                "statistic": round(float(t_stat), 4),
                "p_value": float(f"{p_val:.3e}"),
                "significant_at_0_05": bool(p_val < 0.05),
            }
        )

    purpose_groups = [grp["defaulted"].values for _, grp in df.groupby("loan_purpose")]
    f_stat, anova_p = stats.f_oneway(*purpose_groups)
    rows.append(
        {
            "test": "One-way ANOVA: Default rate across loan_purpose",
            "mean_default": round(float(df["defaulted"].mean()), 4),
            "mean_non_default": np.nan,
            "statistic": round(float(f_stat), 4),
            "p_value": float(f"{anova_p:.3e}"),
            "significant_at_0_05": bool(anova_p < 0.05),
        }
    )
    return pd.DataFrame(rows)


def run_kmeans_segmentation(df: pd.DataFrame, output_dir: Path, n_clusters: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Segment borrowers with K-Means and save the Elbow curve."""
    cluster_cols = [
        "annual_income_inr",
        "debt_to_income",
        "credit_utilization",
        "late_payments_2yr",
        "loan_to_income",
    ]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[cluster_cols])

    ks = list(range(2, 8))
    inertias = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(x_scaled)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(ks, inertias, marker="o", linewidth=2, color="#1f4e79")
    ax.axvline(n_clusters, linestyle="--", color="#c0392b", label=f"Selected k={n_clusters}")
    ax.set_title("K-Means Elbow Method for Borrower Risk Segmentation")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia (Within-Cluster SSE)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "01_elbow_segmentation.png", dpi=150)
    plt.close(fig)

    final_km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    segmented = df.copy()
    segmented["cluster_id"] = final_km.fit_predict(x_scaled)

    profile = (
        segmented.groupby("cluster_id")
        .agg(
            applicants=("applicant_id", "count"),
            default_rate=("defaulted", "mean"),
            avg_income_inr=("annual_income_inr", "mean"),
            avg_dti=("debt_to_income", "mean"),
            avg_utilization=("credit_utilization", "mean"),
            avg_late_payments=("late_payments_2yr", "mean"),
        )
        .reset_index()
        .sort_values("default_rate")
    )
    persona_names = [
        "Prime Low-Risk",
        "Moderate Steady-Income",
        "High-Utilization Stretched",
        "High-DTI Distressed",
    ]
    profile["risk_persona"] = persona_names[: len(profile)]
    profile["default_rate"] = (profile["default_rate"] * 100).round(2)
    profile["avg_income_inr"] = profile["avg_income_inr"].round(0).astype(int)
    profile["avg_dti"] = profile["avg_dti"].round(3)
    profile["avg_utilization"] = profile["avg_utilization"].round(3)
    profile["avg_late_payments"] = profile["avg_late_payments"].round(2)

    persona_map = dict(zip(profile["cluster_id"], profile["risk_persona"]))
    segmented["risk_persona"] = segmented["cluster_id"].map(persona_map)
    return segmented, profile


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def train_and_benchmark_models(df: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    """Train 6 supervised ML models, evaluate on holdout + CV, and save diagnostic plots."""
    x = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["defaulted"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=220, max_depth=9, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=150, learning_rate=0.5, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
        "Gaussian Naive Bayes": GaussianNB(),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    trained_pipelines: dict[str, Pipeline] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        cv_auc = cross_val_score(pipe, x_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(x_train, y_train)
        trained_pipelines[name] = pipe

        y_pred = pipe.predict(x_test)
        y_prob = pipe.predict_proba(x_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves[name] = (fpr, tpr, auc)

        results.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
                "test_roc_auc": round(float(auc), 4),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            }
        )

    benchmark_df = pd.DataFrame(results).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    best_model_name = benchmark_df.loc[0, "model"]
    best_pipe = trained_pipelines[best_model_name]

    # Plot 2: ROC Curve comparison
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for name in benchmark_df["model"]:
        fpr, tpr, auc = roc_curves[name]
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_title("ROC-AUC Benchmark Across Supervised Classifiers")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "02_model_roc_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 3: Confusion Matrix for Best Model
    y_best_pred = best_pipe.predict(x_test)
    cm = confusion_matrix(y_test, y_best_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Default", "Default"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix: {best_model_name}")
    fig.tight_layout()
    fig.savefig(output_dir / "03_confusion_matrix_best.png", dpi=150)
    plt.close(fig)

    # Plot 4: Feature Importance (from Random Forest for interpretability)
    rf_pipe = trained_pipelines["Random Forest"]
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    clean_names = [f.replace("num__", "").replace("cat__", "") for f in feature_names]
    importances = rf_pipe.named_steps["clf"].feature_importances_
    imp_df = (
        pd.DataFrame({"feature": clean_names, "importance": importances})
        .sort_values("importance", ascending=True)
        .tail(10)
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.barh(imp_df["feature"], imp_df["importance"], color="#2e6f95")
    ax.set_title("Top 10 Credit Default Risk Drivers (Random Forest)")
    ax.set_xlabel("Gini Feature Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "04_feature_importance.png", dpi=150)
    plt.close(fig)

    return {
        "benchmark_df": benchmark_df,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipe,
        "rf_pipeline": rf_pipe,
        "x_test": x_test,
        "y_test": y_test,
    }
