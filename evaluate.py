"""Shared evaluation harness, diagnostics, feature importance & bias audit.

Provides standardized metrics and plots across all models (Persistence, Gradient Boosting,
and HMMs). Can be imported by training scripts (train.py, model_b.py) or run directly from
the CLI to evaluate any saved .joblib model(s) on validation or test splits:

    python -m src.evaluate --max-counties 300 --horizon 1
    python -m src.evaluate --max-counties 300 --horizon 1 --split test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
import sys

# Use non-interactive backend so matplotlib saves PNGs cleanly on headless servers/CLI
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
)

from src.config import CLASS_NAMES, FIGURES_DIR, MODELS_DIR, RAW_DIR, REPORTS_DIR, SEED
from src.data import build_weekly_dataset, load_soil
from src.features import add_features, get_feature_columns

# Integer class indices 0..5 corresponding to ["None", "D0", "D1", "D2", "D3", "D4"]
LABELS = list(range(len(CLASS_NAMES)))

# Lookup dictionary mapping 2-digit State FIPS codes (county_fips // 1000) to U.S. Census Regions
STATE_TO_REGION = {
    9: "Northeast", 23: "Northeast", 25: "Northeast", 33: "Northeast", 34: "Northeast",
    36: "Northeast", 42: "Northeast", 44: "Northeast", 50: "Northeast",
    17: "Midwest", 18: "Midwest", 19: "Midwest", 20: "Midwest", 26: "Midwest",
    27: "Midwest", 29: "Midwest", 31: "Midwest", 38: "Midwest", 39: "Midwest",
    46: "Midwest", 55: "Midwest",
    1: "South", 5: "South", 10: "South", 11: "South", 12: "South", 13: "South",
    21: "South", 22: "South", 24: "South", 28: "South", 37: "South", 40: "South",
    45: "South", 47: "South", 48: "South", 51: "South", 54: "South",
    4: "West", 6: "West", 8: "West", 16: "West", 30: "West", 32: "West",
    35: "West", 41: "West", 49: "West", 53: "West", 56: "West",
}



# Core Metrics & Plots 

def persistence_predict(X: pd.DataFrame) -> np.ndarray:
    """Domain baseline: predicts that next week's drought category equals this week's category."""
    return X["score"].round().clip(0, 5).astype(int).to_numpy()


def compute_metrics(y_true, y_pred) -> dict:
    """Compute overall classification and ordinal error metrics.
    - macro_f1: averages F1 equally across all 6 classes so rare D3-D4 droughts count as much as 'None'.
    - mae: treats drought scores 0..5 as ordinal levels to penalize large severity misses more than 1-level slips.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def plot_confusion_matrix(y_true, y_pred, title: str, path: Path) -> None:
    """Save a row-normalized confusion matrix showing per-class recall on the diagonal."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=LABELS, display_labels=CLASS_NAMES,
        normalize="true", values_format=".2f", cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



# Diagnostics: Per-Class, Transitions & Onset

def compute_transition_metrics(df_eval: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Measure early-warning performance specifically when drought conditions change or begin.
    - changed_mask: weeks where target drought class differs from the current week's class (y_{t+h} != y_t).
    - onset_mask: brand-new drought starts where a county goes from 'None' (0) to any drought (D0..D4).
    """
    current_class = df_eval["score"].round().clip(0, 5).astype(int).to_numpy()

    changed_mask = y_true != current_class
    onset_mask = (current_class == 0) & (y_true >= 1)

    return {
        "transition_count": int(changed_mask.sum()),
        "transition_acc": float(accuracy_score(y_true[changed_mask], y_pred[changed_mask])) if changed_mask.any() else 0.0,
        "transition_macro_f1": float(
            f1_score(y_true[changed_mask], y_pred[changed_mask], labels=LABELS, average="macro", zero_division=0)
        ) if changed_mask.any() else 0.0,
        "onset_count": int(onset_mask.sum()),
        # Fraction of true new drought starts where the model predicted at least D0 (>= 1)
        "onset_recall": float(np.mean(y_pred[onset_mask] >= 1)) if onset_mask.any() else 0.0,
    }


def per_class_table(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> pd.DataFrame:
    """Generate a breakdown of precision, recall, F1, and sample count (support) for each class (None..D4)."""
    rep = classification_report(
        y_true, y_pred, labels=LABELS, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    rows = []
    for cls_name in CLASS_NAMES:
        rows.append({
            "model": model_name,
            "class": cls_name,
            "precision": rep[cls_name]["precision"],
            "recall": rep[cls_name]["recall"],
            "f1": rep[cls_name]["f1-score"],
            "support": int(rep[cls_name]["support"]),
        })
    return pd.DataFrame(rows)


# Feature Importance, Bias Audit & NASS Crop Yield Link

def plot_permutation_importance(
    model, X: pd.DataFrame, y: np.ndarray, title: str, path: Path,
    top_n: int = 20, max_samples: int = 25_000, seed: int = SEED
) -> pd.DataFrame:
    """Measure feature importance by shuffling each feature column 5 times and recording how much
    Macro F1 drops, then plot the top-N most influential features as a horizontal bar chart.
    """
    # Subsample up to 25,000 rows so permutation scoring completes in seconds
    if len(X) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=max_samples, replace=False)
        X_sub, y_sub = X.iloc[idx], y[idx]
    else:
        X_sub, y_sub = X, y

    res = permutation_importance(
        model, X_sub, y_sub, scoring="f1_macro", n_repeats=5, random_state=seed, n_jobs=-1
    )
    imp_df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": res.importances_mean,
        "importance_std": res.importances_std,
    }).sort_values("importance_mean", ascending=False)

    # Reverse top-N order so the single most important feature appears at the top of the bar chart
    top = imp_df.head(top_n).iloc[::-1]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#2b5c8f")
    ax.set_xlabel("Mean Macro F1 Decrease when Shuffled")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return imp_df


def run_bias_audit(df_eval: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> pd.DataFrame:
    """Audit model fairness by slicing metrics across U.S. Census regions and irrigated vs. rain-fed counties."""
    audit_df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        # Extract 2-digit state code from 5-digit county FIPS (e.g., 6037 // 1000 = 6 -> California -> West)
        "region": (df_eval["fips"] // 1000).map(STATE_TO_REGION).fillna("Other"),
        # CULTIR_LAND is the percentage of irrigated cultivated land in the county
        "irrigation_group": np.where(df_eval["CULTIR_LAND"] >= 10.0, "Irrigated (>=10%)", "Rain-fed/Other (<10%)"),
    })

    rows = []
    for slice_col in ["region", "irrigation_group"]:
        for group_val, grp in audit_df.groupby(slice_col):
            rows.append({
                "model": model_name,
                "slice_type": slice_col,
                "group": group_val,
                "samples": len(grp),
                **compute_metrics(grp["y_true"], grp["y_pred"]),
            })
    return pd.DataFrame(rows)


def link_crop_yield(
    df_eval: pd.DataFrame, y_pred: np.ndarray, yield_csv_path: Path, out_csv_path: Path
) -> pd.DataFrame | None:
    """Aggregate weekly drought predictions to annual county averages and compute Pearson correlation
    with actual USDA NASS corn and soybean yields (bushels per acre) as a real-world check.
    """
    if not yield_csv_path.exists():
        print(f"[Info] Crop yield file not found at {yield_csv_path}; skipping yield correlation.")
        return None

    yields = pd.read_csv(yield_csv_path)
    df_tmp = df_eval[["fips", "date"]].copy()
    df_tmp["year"] = pd.to_datetime(df_tmp["date"]).dt.year
    df_tmp["pred_drought"] = y_pred
    # Count weeks predicted at D1 (score >= 2) or worse as moderate-to-exceptional drought exposure
    df_tmp["severe_weeks"] = (y_pred >= 2).astype(int)

    annual_drought = df_tmp.groupby(["fips", "year"], as_index=False).agg(
        mean_pred_drought=("pred_drought", "mean"),
        severe_drought_weeks=("severe_weeks", "sum"),
    )
    # Inner-join predicted annual drought exposure with reported county crop yields
    merged = annual_drought.merge(yields, on=["fips", "year"], how="inner")
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv_path, index=False)

    print(f"\nCrop Yield Correlation ({len(merged):,} county-years):")
    for crop, grp in merged.groupby("crop"):
        r = grp["mean_pred_drought"].corr(grp["yield_bu_per_acre"])
        print(f"  {crop:10s}: Pearson r = {r:.4f} (n={len(grp):,})")
    return merged



# Standalone CLI Evaluation Harness

def _predict_from_artifact(
    artifact_path: Path, df_eval: pd.DataFrame, feature_cols: list[str]
) -> tuple[str, np.ndarray, object | None]:
    """Load any saved .joblib artifact (tabular dict bundle or HMM object) and generate predictions."""
    from src.model_b import DroughtHMM, SupervisedClassHMM
    
    # Register custom HMM classes in __main__/module namespace so joblib unpickling works from any entry point
    setattr(sys.modules[__name__], "DroughtHMM", DroughtHMM)
    setattr(sys.modules[__name__], "SupervisedClassHMM", SupervisedClassHMM)

    obj = joblib.load(artifact_path)
    # Tabular models (e.g., Gradient Boosting) are saved as dictionaries containing the estimator + feature list
    if isinstance(obj, dict):
        name = obj.get("name", artifact_path.stem)
        model = obj["model"]
        cols = obj.get("features", feature_cols)
        return name, model.predict(df_eval[cols]), model
    # HMM models are saved directly as custom class instances that accept the full DataFrame
    return artifact_path.stem, obj.predict(df_eval), None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=RAW_DIR)
    p.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    p.add_argument("--max-counties", type=int, default=300)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--yield-csv", type=Path, default=RAW_DIR / "nass" / "crop_yields.csv",
                   help="USDA NASS crop yield CSV from src/download_nass.py")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    max_counties = None if args.max_counties == 0 else args.max_counties

    # Rebuild the exact weekly dataset and 87 causal features for the chosen forecast horizon
    weekly = build_weekly_dataset(args.data_dir, max_counties, SEED)
    soil = load_soil(args.data_dir)
    df = add_features(weekly, soil, horizon=args.horizon)
    feature_cols = get_feature_columns(df)

    # Filter strictly to the requested chronological evaluation split (validation or test)
    df_eval = df[df["split"] == args.split].reset_index(drop=True)
    y_true = df_eval["y"].to_numpy()

    print(f"\n=== Shared Evaluation Harness ({args.split.upper()} | Horizon={args.horizon}w | n={len(df_eval):,}) ===")

    # Always include the persistence baseline alongside every saved model matching the target horizon
    predictions: dict[str, np.ndarray] = {"persistence_baseline": persistence_predict(df_eval)}
    tabular_models: dict[str, object] = {}

    for path in sorted(args.models_dir.glob(f"*h{args.horizon}.joblib")):
        name, preds, estimator = _predict_from_artifact(path, df_eval, feature_cols)
        predictions[name] = preds
        if estimator is not None:
            tabular_models[name] = estimator

    overall_rows, class_tables, bias_tables = [], [], []

    # Compute overall metrics, transition/onset scores, per-class precision/recall, bias slices, and confusion matrices
    for name, y_pred in predictions.items():
        overall_rows.append({
            "model": name,
            **compute_metrics(y_true, y_pred),
            **compute_transition_metrics(df_eval, y_true, y_pred),
        })
        class_tables.append(per_class_table(y_true, y_pred, name))
        bias_tables.append(run_bias_audit(df_eval, y_true, y_pred, name))
        plot_confusion_matrix(
            y_true, y_pred, f"{name} ({args.split}, h={args.horizon})",
            FIGURES_DIR / f"eval_cm_{name}_{args.split}_h{args.horizon}.png",
        )

    # Save summary tables to reports/
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    overall_df = pd.DataFrame(overall_rows).sort_values("macro_f1", ascending=False)
    print("\nOverall + Transition/Onset Results:")
    print(overall_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    overall_df.to_csv(REPORTS_DIR / f"eval_summary_{args.split}_h{args.horizon}.csv", index=False)
    pd.concat(class_tables, ignore_index=True).to_csv(
        REPORTS_DIR / f"eval_per_class_{args.split}_h{args.horizon}.csv", index=False
    )
    pd.concat(bias_tables, ignore_index=True).to_csv(
        REPORTS_DIR / f"eval_bias_audit_{args.split}_h{args.horizon}.csv", index=False
    )

    # Run permutation feature importance and USDA crop yield correlation on the top-ranked tabular model
    for name in overall_df["model"]:
        if name in tabular_models:
            print(f"\nComputing permutation feature importance for {name} ...")
            imp_df = plot_permutation_importance(
                tabular_models[name],
                df_eval[feature_cols],
                y_true,
                f"Top 20 Features — {name} ({args.split}, h={args.horizon})",
                FIGURES_DIR / f"eval_feature_importance_{name}_{args.split}_h{args.horizon}.png",
            )
            imp_df.to_csv(REPORTS_DIR / f"eval_feature_importance_{name}_{args.split}_h{args.horizon}.csv", index=False)
            link_crop_yield(
                df_eval, predictions[name], args.yield_csv,
                REPORTS_DIR / f"eval_crop_yield_link_{args.split}_h{args.horizon}.csv"
            )
            break


if __name__ == "__main__":
    main()