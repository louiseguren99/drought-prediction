"""(Models B): Persistence, Tuned Gradient Boosting, Unsupervised HMM & Supervised HMM.

Trains and compares six drought-forecasting approaches across a chosen forecast horizon (h weeks):
  1. Persistence Baseline: assumes drought severity stays unchanged from week t to t+h.
  2. Logistic Regression: standardized linear baseline with balanced class weights.
  3. Random Forest: bagged ensemble of decision trees with balanced subsample weights.
  4. Tuned Histogram Gradient Boosting: tree-based tabular classifier tuned via randomized search.
  5. Unsupervised Gaussian HMM: learns hidden weather/drought states without labels, then maps states to classes.
  6. Supervised Class-Conditional HMM: trains one HMM per drought class (0..5) on 4-week lookback windows.
  

Example usage:
    python -m src.model_b --max-counties 300 --horizon 1
    python -m src.model_b --max-counties 300 --horizon 4 --evaluate-test
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FIGURES_DIR, MODELS_DIR, RAW_DIR, REPORTS_DIR, SEED
from src.data import build_weekly_dataset, load_soil
from src.evaluate import compute_metrics, persistence_predict, plot_confusion_matrix
from src.features import add_features, get_feature_columns

# Compact feature subsets used by the sequential HMM models
# (HMMs work best on low-dimensional continuous trajectories rather than all 87 tabular features)
UNSUP_HMM_FEATURES = ["score", "PRECTOT", "T2M", "QV2M"]
SUP_HMM_FEATURES = ["score", "score_change_1w", "PRECTOT_sum_4w", "T2M_mean_4w", "QV2M"]
ALL_MODEL_KEYS = [
    "logistic_regression",
    "random_forest",
    "gb_tuned",
    "unsupervised_hmm",
    "supervised_hmm",
]

# Unsupervised Hidden Markov Model (Single 8-state HMM)
class DroughtHMM:
    """Single unsupervised GaussianHMM with hidden states mapped post-hoc to drought classes."""

    def __init__(self, n_states: int = 8, seed: int = SEED):
        self.n_states = n_states
        # Standardize features to zero mean and unit variance so no single weather variable dominates
        self.scaler = StandardScaler()
        # Diagonal covariance models each feature's variance independently per hidden state
        self.model = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=50,
            random_state=seed,
            min_covar=1e-3,
        )
        # Lookup array that maps each learned hidden state (0..n_states-1) to a USDM class (0..5)
        self.state_to_class: np.ndarray | None = None

    def _prepare(self, df: pd.DataFrame):
        """Sort rows chronologically within each county so sequence boundaries are valid."""
        ordered = df.sort_values(["fips", "date"]).reset_index()
        X = self.scaler.transform(ordered[UNSUP_HMM_FEATURES])
        # Tell hmmlearn how many weeks belong to each county so sequences don't bleed across counties
        lengths = ordered.groupby("fips", sort=False).size().tolist()
        return ordered, X, lengths

    def fit(self, train_df: pd.DataFrame) -> "DroughtHMM":
        """Fit the unsupervised HMM on county time series and map each hidden state to a USDM class."""
        ordered = train_df.sort_values(["fips", "date"]).reset_index(drop=True)
        self.scaler.fit(ordered[UNSUP_HMM_FEATURES])
        X = self.scaler.transform(ordered[UNSUP_HMM_FEATURES])
        lengths = ordered.groupby("fips", sort=False).size().tolist()

        # Discover latent regimes without looking at target drought labels (y)
        self.model.fit(X, lengths=lengths)
        # Decode the most likely hidden state sequence (Viterbi algorithm) for training rows
        states = self.model.predict(X, lengths=lengths)
        y = ordered["y"].to_numpy()

        # Map each hidden state to a drought category using inverse-frequency class weights
        # so rare D1-D4 droughts aren't drowned out by the overwhelming majority 'None' (0) class
        class_counts = np.bincount(y, minlength=6).clip(min=1)
        weights = 1.0 / class_counts

        self.state_to_class = np.zeros(self.n_states, dtype=int)
        for s in range(self.n_states):
            mask = states == s
            if np.any(mask):
                # Assign state s to whichever drought class has the highest weighted frequency in that state
                self.state_to_class[s] = int(
                    np.bincount(y[mask], weights=weights[y[mask]], minlength=6).argmax()
                )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Decode hidden states on new data and convert them to drought categories in original row order."""
        ordered, X, lengths = self._prepare(df)
        states = self.model.predict(X, lengths=lengths)
        preds = np.empty(len(df), dtype=int)
        # Restore original DataFrame row ordering using the saved 'index' column
        preds[ordered["index"].to_numpy()] = self.state_to_class[states]
        return preds



# Supervised Class-Conditional HMM (One HMM per drought class 0..5)
class SupervisedClassHMM:
    """Trains 6 separate GaussianHMMs (one per target drought class 0..5)
    on short causal lookback windows of each county's weather and drought history.
    """

    def __init__(self, n_states: int = 3, seq_len: int = 4, prior_weight: float = 0.5, seed: int = SEED):
        self.n_states = n_states
        self.seq_len = seq_len # Number of trailing weeks (t-3..t) fed into each trajectory
        self.prior_weight = prior_weight # Dampens class priors so rare droughts can still be predicted
        self.seed = seed
        self.scaler = StandardScaler()
        self.class_hmms: dict[int, GaussianHMM] = {}
        self.log_priors = np.zeros(6)

    def _build_windows(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Extract (N, seq_len, n_features) causal lookback windows per county without cross-county leakage."""
        ordered = df.sort_values(["fips", "date"]).reset_index()
        scaled = self.scaler.transform(ordered[SUP_HMM_FEATURES])
        fips = ordered["fips"].to_numpy()
        orig_idx = ordered["index"].to_numpy()

        windows, valid_rows = [], []
        # Find the starting row index of each county block
        _, start_idx = np.unique(fips, return_index=True)
        splits = np.append(np.sort(start_idx), len(fips))

        # Build sliding windows strictly within each individual county
        for s, e in zip(splits[:-1], splits[1:]):
            county_X = scaled[s:e]
            county_idx = orig_idx[s:e]
            for t in range(len(county_X)):
                start = max(0, t - self.seq_len + 1)
                win = county_X[start : t + 1]
                # For the first few weeks of a county's history, left-pad by repeating the earliest week
                if len(win) < self.seq_len:
                    pad = np.repeat(win[:1], self.seq_len - len(win), axis=0)
                    win = np.vstack([pad, win])
                windows.append(win)
                valid_rows.append(county_idx[t])

        return np.array(windows, dtype=np.float64), np.array(valid_rows)

    def fit(self, train_df: pd.DataFrame) -> "SupervisedClassHMM":
        """Train one dedicated HMM per future drought class using only trajectories leading to that class."""
        self.scaler.fit(train_df[SUP_HMM_FEATURES])
        windows, valid_rows = self._build_windows(train_df)
        y = train_df["y"].to_numpy()[valid_rows]

        # Compute empirical log-prior probabilities log P(c) for Bayes decision rule at inference
        counts = np.bincount(y, minlength=6).clip(min=1)
        self.log_priors = np.log(counts / counts.sum())

        for cls in range(6):
            # Filter lookback trajectories that precede target drought class `cls`
            cls_windows = windows[y == cls]
            # Cap majority-class sequences at 25,000 for fast EM training without losing distribution coverage
            if len(cls_windows) > 25_000:
                rng = np.random.default_rng(self.seed + cls)
                cls_windows = cls_windows[rng.choice(len(cls_windows), 25_000, replace=False)]

            # Reduce hidden state count if a rare class (e.g., D4) has few training trajectories
            k = min(self.n_states, max(1, len(cls_windows) // 25))
            hmm = GaussianHMM(
                n_components=k,
                covariance_type="diag",
                n_iter=40,
                random_state=self.seed + cls,
                min_covar=1e-2,
            )
            # Flatten (N, seq_len, F) into (N * seq_len, F) and pass sequence lengths to hmmlearn
            flat_X = cls_windows.reshape(-1, len(SUP_HMM_FEATURES))
            lengths = [self.seq_len] * len(cls_windows)
            hmm.fit(flat_X, lengths=lengths)
            self.class_hmms[cls] = hmm
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Score each county's 4-week window under all 6 class HMMs and pick the highest-scoring class."""
        windows, valid_rows = self._build_windows(df)
        n = len(windows)
        flat_X = windows.reshape(-1, len(SUP_HMM_FEATURES))
        lengths = [self.seq_len] * n
        scores = np.full((n, 6), -np.inf)

        for cls, hmm in self.class_hmms.items():
            # Compute log-likelihood log P(X_{t-3:t} | theta_cls) for every window
            _, posteriors = hmm.score_samples(flat_X, lengths=lengths)
            log_prob = np.array([hmm.score(w) for w in windows]) if n < 500 else self._batch_score(hmm, windows)
            # Combine sequence likelihood with weighted class prior: log P(X | cls) + w * log P(cls)
            scores[:, cls] = log_prob + self.prior_weight * self.log_priors[cls]

        preds = np.empty(len(df), dtype=int)
        # Assign each row to the class with the maximum posterior score in original DataFrame order
        preds[valid_rows] = np.argmax(scores, axis=1)
        return preds

    def _batch_score(self, hmm: GaussianHMM, windows: np.ndarray) -> np.ndarray:
        """Vectorized forward-pass log-likelihood for (N, seq_len, F) windows (much faster than looping)."""
        from scipy.special import logsumexp

        # Compute Gaussian emission log-probabilities for every timestep and hidden state: (N, seq_len, K)
        flat_X = windows.reshape(-1, windows.shape[-1])
        framelogprob = hmm._compute_log_likelihood(flat_X).reshape(len(windows), self.seq_len, -1)

        log_start = np.log(np.maximum(hmm.startprob_, 1e-12))
        log_trans = np.log(np.maximum(hmm.transmat_, 1e-12))

        # Initialize forward variable alpha at t=0, then propagate across t=1..seq_len-1 in log-space
        log_alpha = log_start + framelogprob[:, 0, :]
        for t in range(1, self.seq_len):
            log_alpha = framelogprob[:, t, :] + logsumexp(log_alpha[:, :, None] + log_trans[None, :, :], axis=1)
        # Sum over final hidden states to obtain total sequence log-likelihood per window
        return logsumexp(log_alpha, axis=1)


# Tabular Models (Logistic Regression, Random Forest & GB Tuning)
def get_baseline_tabular_models(seed: int = SEED) -> dict:
    """Standard tabular models imported from train.py for direct comparison."""
    return {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
        ),
    }


def tune_logistic_regression(
    X_train, y_train, X_val, y_val, seed=SEED
):
    param_grid = {
        "logisticregression__C": [0.1, 1, 10],
    }

    best_model = None
    best_params = None
    best_f1 = -1
    logs = []

    for c in param_grid["logisticregression__C"]:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                C=c,
                max_iter=2000,
                class_weight="balanced",
                random_state=seed
            )
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        metrics = compute_metrics(y_val, predictions)

        logs.append({"C": c, **metrics})

        print(f"LR C={c}: Macro F1={metrics['macro_f1']:.4f}")

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_model = model
            best_params = {"C": c}

    return best_model, best_params, pd.DataFrame(logs)


def tune_random_forest(
    X_train, y_train, X_val, y_val, seed=SEED
):
    param_grid = [
        {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 2},
        {"n_estimators": 100, "max_depth": 15, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 2},
    ]

    best_model = None
    best_params = None
    best_f1 = -1
    logs = []

    for params in param_grid:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                **params,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed
            )
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        metrics = compute_metrics(y_val, predictions)

        logs.append({**params, **metrics})

        print(
            f"RF {params}: Macro F1={metrics['macro_f1']:.4f}"
        )

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_model = model
            best_params = params

    return best_model, best_params, pd.DataFrame(logs)


def tune_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_iter: int = 8,
    seed: int = SEED,
):
    """Run randomized hyperparameter search on the training split and select the best model on validation Macro F1."""
    param_grid = {
        "learning_rate": [0.03, 0.05, 0.1],
        "max_iter": [200, 350, 500],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [20, 50, 100],
        "l2_regularization": [0.0, 1.0, 5.0],
        "class_weight": ["balanced", None],
    }
    # Sample `n_iter` random hyperparameter combinations reproducibly
    candidates = list(ParameterSampler(param_grid, n_iter=n_iter, random_state=seed))

    best_f1 = -1.0
    best_model = None
    best_params = {}
    logs = []

    for i, params in enumerate(candidates, 1):
        start = time.perf_counter()
        gb = HistGradientBoostingClassifier(random_state=seed, **params)
        gb.fit(X_train, y_train)
        elapsed = round(time.perf_counter() - start, 2)

        # Evaluate candidate on the chronological validation split (2017-2018)
        metrics = compute_metrics(y_val, gb.predict(X_val))
        logs.append({"trial": i, "fit_seconds": elapsed, **params, **metrics})
        print(f"  [Trial {i}/{n_iter}] macro_f1={metrics['macro_f1']:.4f} | {params}")

        # Keep the model configuration that achieves the highest validation Macro F1
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_model = gb
            best_params = params

    return best_model, best_params, pd.DataFrame(logs)

# Main loop
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-counties", type=int, default=300, help="0 for all 3,109 counties")
    parser.add_argument("--horizon", type=int, default=1, help="weeks ahead to forecast")
    parser.add_argument("--models", nargs="+", choices=ALL_MODEL_KEYS, default=ALL_MODEL_KEYS,
                        help="subset of models to train (default: all)")
    parser.add_argument("--n-iter", type=int, default=8, help="GB tuning trials")
    parser.add_argument("--hmm-states", type=int, default=8, help="states for unsupervised HMM")
    parser.add_argument("--sup-hmm-states", type=int, default=3, help="states per class for supervised HMM")
    parser.add_argument("--evaluate-test", action="store_true", help="score test set once at the end")
    args = parser.parse_args()

    selected = set(args.models)

    # Load daily weather + static soil data, aggregate to weekly, and engineer 87 causal features
    max_counties = None if args.max_counties == 0 else args.max_counties
    weekly = build_weekly_dataset(RAW_DIR, max_counties, SEED)
    soil = load_soil(RAW_DIR)
    df = add_features(weekly, soil, horizon=args.horizon)
    features = get_feature_columns(df)

    # Partition strictly by time (2000-2016 train, 2017-2018 validation, 2019-2020 test)
    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "validation"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)

    X_train, y_train = train[features], train["y"].to_numpy()
    X_val, y_val = val[features], val["y"].to_numpy()

    print(f"Train={len(train):,} | Val={len(val):,} | Features={len(features)} | Horizon={args.horizon}w")
    print(f"Training subset: {sorted(selected)}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Model 1: Persistence Baseline (predicts y_{t+h} = y_t)
    val_base = persistence_predict(X_val)
    results = [{"model": "persistence_baseline", **compute_metrics(y_val, val_base)}]
    fitted_tabular = {}
    fitted_hmms = {}


    # Models 2 & 3: Tuned Logistic Regression and Random Forest
    tuning_functions = {
        "logistic_regression": tune_logistic_regression,
        "random_forest": tune_random_forest,
    }
    for base_name, tune_function in tuning_functions.items():
        if base_name not in selected:
            continue
        model_name = f"{base_name}_h{args.horizon}"
        print(f"\nTuning {model_name}...")
        best_model, best_params, tuning_df = tune_function(
            X_train, y_train, X_val, y_val
        )
        val_pred = best_model.predict(X_val)
        metrics = compute_metrics(y_val, val_pred)
        results.append({
            "model": model_name,
            **metrics
        })
        fitted_tabular[model_name] = best_model
        plot_confusion_matrix(
            y_val,
            val_pred,
            f"{base_name.replace('_', ' ').title()} (h={args.horizon})",
            FIGURES_DIR / f"cm_{model_name}.png",
        )
        # Save tuning experiment results
        tuning_df.to_csv(
            REPORTS_DIR / f"models_b_{base_name}_tuning_h{args.horizon}.csv",
            index=False
        )
        # Save selected parameters
        config = {
            "name": model_name,
            "horizon": args.horizon,
            "best_params": best_params,
            "validation_macro_f1": metrics["macro_f1"]
        }
        with open(
            MODELS_DIR / f"{model_name}_config.json", "w"
        ) as f:
            json.dump(config, f, indent=2)
        # Save the trained model
        joblib.dump(
            {
                "model": best_model,
                "features": features,
                "horizon": args.horizon,
                "name": model_name,
                "params": best_params
            },
            MODELS_DIR / f"{model_name}.joblib"
        )
        print(
            f"Best {model_name}: {best_params} | "
            f"Validation Macro F1: {metrics['macro_f1']:.4f}"
        )


    # Model 4: Tuned Gradient Boosting
    if "gb_tuned" in selected:
        print("\nTuning Gradient Boosting...")
        best_gb, best_gb_params, tuning_df = tune_gradient_boosting(
            X_train, y_train, X_val, y_val, n_iter=args.n_iter
        )
        val_gb = best_gb.predict(X_val)
        gb_name = f"gb_tuned_h{args.horizon}"
        results.append({"model": gb_name, **compute_metrics(y_val, val_gb)})
        fitted_tabular[gb_name] = best_gb
        plot_confusion_matrix(
            y_val, val_gb, f"Tuned Gradient Boosting (h={args.horizon})",
            FIGURES_DIR / f"cm_{gb_name}.png",
        )
        tuning_df.to_csv(REPORTS_DIR / f"models_b_gb_trials_h{args.horizon}.csv", index=False)
        joblib.dump(
            {"model": best_gb, "features": features, "horizon": args.horizon, "name": gb_name, "params": best_gb_params},
            MODELS_DIR / f"{gb_name}.joblib",
        )
        with open(MODELS_DIR / f"{gb_name}_config.json", "w") as f:
            json.dump({"name": gb_name, "horizon": args.horizon, "best_params": best_gb_params}, f, indent=2)

    # Model 5: Unsupervised Gaussian HMM
    if "unsupervised_hmm" in selected:
        print(f"\nTraining Unsupervised Gaussian HMM ({args.hmm_states} states)...")
        unsup_hmm = DroughtHMM(n_states=args.hmm_states, seed=SEED).fit(train)
        val_unsup = unsup_hmm.predict(val)
        unsup_name = f"unsupervised_hmm_h{args.horizon}"
        results.append({"model": unsup_name, **compute_metrics(y_val, val_unsup)})
        fitted_hmms[unsup_name] = unsup_hmm
        plot_confusion_matrix(
            y_val, val_unsup, f"Unsupervised HMM (h={args.horizon})",
            FIGURES_DIR / f"cm_{unsup_name}.png",
        )
        joblib.dump(unsup_hmm, MODELS_DIR / f"{unsup_name}.joblib")

    # Model 6: Supervised Class-Conditional HMM
    if "supervised_hmm" in selected:
        print(f"\nTraining Supervised Class-Conditional HMM ({args.sup_hmm_states} states/class)...")
        sup_hmm = SupervisedClassHMM(n_states=args.sup_hmm_states, seq_len=4, prior_weight=0.5, seed=SEED).fit(train)
        val_sup = sup_hmm.predict(val)
        sup_name = f"supervised_hmm_h{args.horizon}"
        results.append({"model": sup_name, **compute_metrics(y_val, val_sup)})
        fitted_hmms[sup_name] = sup_hmm
        plot_confusion_matrix(
            y_val, val_sup, f"Supervised Class HMM (h={args.horizon})",
            FIGURES_DIR / f"cm_{sup_name}.png",
        )
        joblib.dump(sup_hmm, MODELS_DIR / f"{sup_name}.joblib")

    # Print validation results for the trained subset (only overwrite full CSV when all models are run)
    table = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    print("\nValidation Results:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if selected == set(ALL_MODEL_KEYS):
        table.to_csv(REPORTS_DIR / f"models_b_val_h{args.horizon}.csv", index=False)

    # Optionally evaluate trained models on the held-out 2019-2020 test split
    if args.evaluate_test:
        X_test, y_test = test[features], test["y"].to_numpy()
        test_rows = [
            {"model": "persistence_baseline", **compute_metrics(y_test, persistence_predict(X_test))},
        ]
        for model_name, model in fitted_tabular.items():
            test_rows.append({"model": model_name, **compute_metrics(y_test, model.predict(X_test))})
        for model_name, hmm_model in fitted_hmms.items():
            test_rows.append({"model": model_name, **compute_metrics(y_test, hmm_model.predict(test))})
        test_results = pd.DataFrame(test_rows).sort_values("macro_f1", ascending=False)
        print("\nTest Results:")
        print(test_results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        if selected == set(ALL_MODEL_KEYS):
            test_results.to_csv(REPORTS_DIR / f"models_b_test_h{args.horizon}.csv", index=False)


if __name__ == "__main__":
    main()