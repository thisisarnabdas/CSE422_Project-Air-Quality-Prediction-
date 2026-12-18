"""Air Quality Prediction for CSE 422.

Predicts the CO level (Very low, Low, Moderate, High, Very High) from the Air Quality
UCI dataset with a decision tree, a random forest and K nearest neighbors.

What changed compared with the first version of this project:

1. CO_GT is not used as an input feature. The target is derived from CO_GT, so using it
   as an input leaked the answer and produced perfect looking scores.
2. The data is split once, with stratification, before anything is fitted. Imputation
   and scaling happen inside pipelines that are fitted on the training rows only.
3. The -200 sentinel becomes NaN. Rows with missing CO_GT are dropped because their
   CO level is not reliable. Columns that are more than 80 percent missing are dropped
   (this removes NMHC_GT).
4. Only KNN is scaled. Trees do not depend on the scale of the features.
5. Metrics use the order (y_true, y_pred) and weighted averages.

Run it with:  python air_quality_prediction.py
The dataset downloads itself from UCI if it is not already in data/.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: safe for scripts/CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.30
UCI_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
DATA_CANDIDATES = [
    Path("data/AirQualityUCI.csv"),
    Path("AirQualityUCI.csv"),
    Path("/content/AirQualityUCI.csv"),  # Google Colab
]
TARGET = "CO_level"
# Ordered CO severity levels (low -> high).
CO_LEVELS = ["Very low", "Low", "Moderate", "High", "Very High"]
# CO_level is derived from CO_GT (mg/m^3) with explicit, documented bins:
#   Very low:  CO_GT < 1 | Low: [1, 2) | Moderate: [2, 4)
#   High:      [4, 6)    | Very High: CO_GT >= 6
CO_EDGES = [-np.inf, 1.0, 2.0, 4.0, 6.0, np.inf]
NAME_MAP = {  # UCI header names -> clean names used in this project
    "CO(GT)": "CO_GT", "PT08.S1(CO)": "PT08_S1_CO", "NMHC(GT)": "NMHC_GT",
    "C6H6(GT)": "C6H6_GT", "PT08.S2(NMHC)": "PT08_S2_NMHC", "NOx(GT)": "Nox_GT",
    "PT08.S3(NOx)": "PT08_S3_Nox", "NO2(GT)": "NO2_GT",
    "PT08.S4(NO2)": "PT08_S4_NO2", "PT08.S5(O3)": "PT08_S5_O3",
}
DROP_ALWAYS = ["Date", "Time", "CO_GT"]  # timestamps unused; CO_GT = target source (leakage)


def find_or_download_data(explicit: Path | None = None) -> Path:
    """Locate AirQualityUCI.csv locally or download it from UCI."""
    if explicit:
        if not explicit.exists():
            raise FileNotFoundError(f"Dataset not found: {explicit}")
        return explicit
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    dest = DATA_CANDIDATES[0]
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Dataset not found locally. Downloading from {UCI_URL}")
    with urllib.request.urlopen(UCI_URL, timeout=120) as response, \
            zipfile.ZipFile(io.BytesIO(response.read())) as archive:
        archive.extract("AirQualityUCI.csv", path=dest.parent)
    return dest


def load_raw(path: Path) -> pd.DataFrame:
    """Read the UCI file (';' + decimal ',') or a comma separated variant with decimal points."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        header = fh.readline()
    if ";" in header:
        df = pd.read_csv(path, sep=";", decimal=",")
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # trailing empty cols in UCI file
    df = df.rename(columns=NAME_MAP)
    if "Date" in df.columns:  # drop blank trailing lines present in the UCI file
        df = df.dropna(subset=["Date"])
    return df.reset_index(drop=True)


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Sentinel handling, target derivation, dropping the leakage column, split of X and y."""
    info: dict = {"rows_raw": len(df)}
    df = df.replace(-200, np.nan)  # UCI sentinel for missing observations

    # Target: derive from CO_GT if absent (original UCI file has no CO_level).
    if TARGET not in df.columns:
        if "CO_GT" not in df.columns:
            raise ValueError(f"Cannot derive {TARGET}: no CO_GT column in the input file")
        df[TARGET] = pd.cut(df["CO_GT"], bins=CO_EDGES, labels=CO_LEVELS, right=False)
    # Rows with missing CO_GT have an unreliable/underivable label -> drop them
    # (the original notebook filled CO_GT with the mean and kept those labels).
    # A pre-labelled file without CO_GT drops only on the missing-label check.
    before = len(df)
    df = df.dropna(subset=[c for c in ("CO_GT", TARGET) if c in df.columns]).copy()
    info["rows_dropped_missing_co_gt"] = before - len(df)

    # Drop any column that is >80% missing (this drops NMHC_GT, ~90% missing).
    missing_frac = df.isna().mean()
    dropped = [c for c in df.columns if missing_frac[c] > 0.80 and c not in (TARGET, "CO_GT")]
    if dropped:
        info["columns_dropped_high_missing"] = {c: round(float(missing_frac[c]), 3) for c in dropped}
        df = df.drop(columns=dropped)

    y = df[TARGET].astype("category")
    # Features by name; CO_GT excluded to avoid target leakage.
    feature_cols = [c for c in df.columns
                    if c not in DROP_ALWAYS + dropped + [TARGET]
                    and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feature_cols].copy()
    info["feature_columns"] = feature_cols
    info["rows_modeling"] = len(df)
    info["class_counts"] = y.value_counts().reindex(CO_LEVELS).fillna(0).astype(int).to_dict()
    return X, y, info


def build_models() -> dict[str, Pipeline]:
    """One factory: imputation (+ scaling for KNN only), fitted later on train."""

    def imputer() -> SimpleImputer:
        return SimpleImputer(strategy="median")

    return {
        "Decision Tree": Pipeline([
            ("imputer", imputer()),
            ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", imputer()),
            ("model", RandomForestClassifier(
                n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
        "K nearest neighbors": Pipeline([
            ("imputer", imputer()),
            ("scaler", MinMaxScaler()),  # KNN measures distances, so it needs scaling
            ("model", KNeighborsClassifier(n_neighbors=3)),
        ]),
    }


def evaluate(models, X_train, X_test, y_train, y_test) -> tuple[pd.DataFrame, dict]:
    """Fit every pipeline on train only; report weighted P/R/F1 on test."""
    rows, predictions = [], {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        pred_train, pred_test = pipe.predict(X_train), pipe.predict(X_test)
        predictions[name] = pred_test
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, pred_test, average="weighted", zero_division=0)
        rows.append({
            "Model": name,
            "Train Accuracy": accuracy_score(y_train, pred_train),
            "Test Accuracy": accuracy_score(y_test, pred_test),
            "Precision (weighted)": p, "Recall (weighted)": r, "F1 (weighted)": f1,
        })
        print(f"\n=== {name} (test) ===\n"
              f"{classification_report(y_test, pred_test, zero_division=0)}")
    return pd.DataFrame(rows).set_index("Model"), predictions


def save_figures(X, y, results, predictions, y_test, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Target distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    counts = y.value_counts().reindex(CO_LEVELS)
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index,
                palette="viridis", legend=False, ax=ax)
    ax.set_title("CO level distribution"); ax.set_ylabel("Rows")
    fig.tight_layout(); fig.savefig(fig_dir / "target_distribution.png", dpi=200); plt.close(fig)

    # Feature distributions (all numeric features, one compact figure)
    n_rows = (len(X.columns) + 3) // 4
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 8 * n_rows / 3))
    for ax, col in zip(axes.flat, X.columns):
        sns.histplot(X[col].dropna(), kde=True, ax=ax, color="#2a9d8f")
        ax.set_title(col, fontsize=10)
    for ax in axes.flat[len(X.columns):]:
        ax.axis("off")
    fig.suptitle("Feature distributions"); fig.tight_layout()
    fig.savefig(fig_dir / "distributions.png", dpi=200); plt.close(fig)

    # Correlation among numeric features (pairwise, sentinel already NaN)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(X.corr(numeric_only=True), annot=True, fmt=".2f", cmap="viridis",
                linewidths=0.5, ax=ax)
    ax.set_title("Correlation between air-quality attributes")
    fig.tight_layout(); fig.savefig(fig_dir / "correlation.png", dpi=200); plt.close(fig)

    # Train vs test accuracy
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(results)); w = 0.35
    ax.bar(x - w / 2, results["Train Accuracy"], w, label="Train", color="#4361ee")
    ax.bar(x + w / 2, results["Test Accuracy"], w, label="Test", color="#f72585")
    ax.set_xticks(x, results.index); ax.set_ylim(0, 1.15)
    ax.set_ylabel("Accuracy"); ax.set_title("Train vs test accuracy"); ax.legend()
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "accuracy_comparison.png", dpi=200); plt.close(fig)

    # Precision / recall / F1 (weighted, test)
    fig, ax = plt.subplots(figsize=(9, 5))
    cols = ["Precision (weighted)", "Recall (weighted)", "F1 (weighted)"]
    labels = ["Precision", "Recall", "F1"]
    width = 0.8 / len(cols)
    for i, (col, lab) in enumerate(zip(cols, labels)):
        bars = ax.bar(np.arange(len(results)) + i * width, results[col], width, label=lab)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xticks(np.arange(len(results)) + width, results.index)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Score (weighted)")
    ax.set_title("Test precision, recall and F1"); ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "prf_comparison.png", dpi=200); plt.close(fig)

    # Confusion matrices (correct order: rows=true, cols=predicted)
    fig, axes = plt.subplots(1, len(predictions), figsize=(6 * len(predictions), 5),
                             squeeze=False)
    for ax, (name, pred) in zip(axes.flat, predictions.items()):
        cm = confusion_matrix(y_test, pred, labels=CO_LEVELS)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=CO_LEVELS, yticklabels=CO_LEVELS)
        ax.set_title(f"{name} (test)"); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.suptitle("Confusion matrices (test set)")
    fig.tight_layout(); fig.savefig(fig_dir / "confusion_matrices.png", dpi=200); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Air Quality Prediction (CSE 422)")
    parser.add_argument("--data-path", type=Path, default=None,
                        help="Path to AirQualityUCI.csv (found or downloaded automatically if omitted)")
    parser.add_argument("--fig-dir", type=Path, default=Path("report/figs"))
    parser.add_argument("--results-path", type=Path, default=Path("results/metrics.csv"))
    args = parser.parse_args()

    path = find_or_download_data(args.data_path)
    df = load_raw(path)
    X, y, info = prepare(df)
    print(pd.Series(info).to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    results, predictions = evaluate(build_models(), X_train, X_test, y_train, y_test)
    print("\n=== Summary (test, weighted) ===")
    print(results.round(4).to_string())

    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(args.results_path)
    save_figures(X, y, results, predictions, y_test, args.fig_dir)
    print(f"\nSaved {args.results_path} and figures to {args.fig_dir}/")


if __name__ == "__main__":
    main()
