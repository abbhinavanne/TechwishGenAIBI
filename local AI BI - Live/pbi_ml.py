"""
pbi_ml.py  —  ML Studio Engine  v1.1
======================================
Provides two modes:

  Schema Mode  (no data):
    Given a PBIR / DB schema dict, infer likely ML problem types and
    generate a ready-to-run Python script that the user can execute
    against their own data.

  Data Mode  (with live DB connection):
    Fetch data, preprocess, auto-detect problem type, train multiple
    models, evaluate, return results + the same Python script.

Supported model families
------------------------
  Regression       : LinearRegression, Ridge, Lasso, ElasticNet,
                     RandomForestRegressor, GradientBoostingRegressor,
                     SVR, KNeighborsRegressor, DecisionTreeRegressor,
                     ExtraTreesRegressor
  Classification   : LogisticRegression, RandomForestClassifier,
                     GradientBoostingClassifier, SVC, KNeighborsClassifier,
                     DecisionTreeClassifier, ExtraTreesClassifier,
                     GaussianNB, AdaBoostClassifier
  Time-Series      : LinearRegression-lag (light, pure sklearn),
                     ExponentialSmoothing (statsmodels optional)

Scale-sensitive models (SVR, SVC, KNN, LogisticRegression) are automatically
wrapped in a StandardScaler pipeline so raw unscaled features don't silently
produce bad results.

All model training runs in-process using scikit-learn.  The LLM is used
ONLY for the optional natural-language explanation step.

Dependencies:
  pip install scikit-learn pandas numpy
  pip install statsmodels          # optional — for ExponentialSmoothing
"""

from __future__ import annotations

import io
import json
import textwrap
import traceback
from datetime import datetime
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# AVAILABILITY
# ─────────────────────────────────────────────────────────────────────────────

def ml_available() -> bool:
    try:
        import sklearn   # noqa: F401
        import pandas    # noqa: F401
        import numpy     # noqa: F401
        return True
    except ImportError:
        return False


def ml_missing_packages() -> list[str]:
    missing = []
    for pkg in ("sklearn", "pandas", "numpy"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg if pkg != "sklearn" else "scikit-learn")
    return missing


# ─────────────────────────────────────────────────────────────────────────────
# MODEL REGISTRY
# ─────────────────────────────────────────────────────────────────────────────

REGRESSION_MODELS = {
    "linear_regression":           "Linear Regression",
    "ridge":                       "Ridge",
    "lasso":                       "Lasso",
    "elastic_net":                 "ElasticNet",
    "random_forest_regressor":     "Random Forest",
    "gradient_boosting_regressor": "Gradient Boosting",
    "extra_trees_regressor":       "Extra Trees",
    "decision_tree_regressor":     "Decision Tree",
    "knn_regressor":               "K-Nearest Neighbors",
    "svr":                         "Support Vector Regression",
}

CLASSIFICATION_MODELS = {
    "logistic_regression":            "Logistic Regression",
    "random_forest_classifier":       "Random Forest",
    "gradient_boosting_classifier":   "Gradient Boosting",
    "extra_trees_classifier":         "Extra Trees",
    "decision_tree_classifier":       "Decision Tree",
    "knn_classifier":                 "K-Nearest Neighbors",
    "svc":                            "Support Vector Classifier",
    "gaussian_nb":                    "Gaussian Naïve Bayes",
    "adaboost_classifier":            "AdaBoost",
}

TIME_SERIES_MODELS = {
    "lr_lag":                 "Linear Regression (Lag Features)",
    "exponential_smoothing":  "Exponential Smoothing",
}

ALL_MODELS = {**REGRESSION_MODELS, **CLASSIFICATION_MODELS, **TIME_SERIES_MODELS}

# Models that require feature scaling; wrapped in Pipeline(StandardScaler, model)
_SCALE_SENSITIVE = frozenset({
    "svr", "svc", "knn_regressor", "knn_classifier", "logistic_regression",
})


def _build_model(model_key: str, problem_type: str):
    """Instantiate a sklearn estimator (or Pipeline) from a model key."""
    from sklearn.linear_model import (
        LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
    )
    from sklearn.ensemble import (
        RandomForestRegressor, RandomForestClassifier,
        GradientBoostingRegressor, GradientBoostingClassifier,
        ExtraTreesRegressor, ExtraTreesClassifier,
        AdaBoostClassifier
    )
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
    from sklearn.svm import SVR, SVC
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    raw_models = {
        "linear_regression":            LinearRegression(),
        "ridge":                        Ridge(),
        "lasso":                        Lasso(max_iter=5000),
        "elastic_net":                  ElasticNet(max_iter=5000),
        "random_forest_regressor":      RandomForestRegressor(n_estimators=100, random_state=42),
        "gradient_boosting_regressor":  GradientBoostingRegressor(n_estimators=100, random_state=42),
        "extra_trees_regressor":        ExtraTreesRegressor(n_estimators=100, random_state=42),
        "decision_tree_regressor":      DecisionTreeRegressor(random_state=42),
        "knn_regressor":                KNeighborsRegressor(n_neighbors=5),
        "svr":                          SVR(kernel="rbf"),
        "logistic_regression":          LogisticRegression(max_iter=1000, random_state=42),
        "random_forest_classifier":     RandomForestClassifier(n_estimators=100, random_state=42),
        "gradient_boosting_classifier": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "extra_trees_classifier":       ExtraTreesClassifier(n_estimators=100, random_state=42),
        "decision_tree_classifier":     DecisionTreeClassifier(random_state=42),
        "knn_classifier":               KNeighborsClassifier(n_neighbors=5),
        "svc":                          SVC(kernel="rbf", probability=True, random_state=42),
        "gaussian_nb":                  GaussianNB(),
        "adaboost_classifier":          AdaBoostClassifier(n_estimators=100, random_state=42),
    }

    estimator = raw_models.get(model_key)
    if estimator is None:
        return None

    if model_key in _SCALE_SENSITIVE:
        return Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    return estimator


# ─────────────────────────────────────────────────────────────────────────────
# PROBLEM DETECTION
# ─────────────────────────────────────────────────────────────────────────────

_DATE_KEYWORDS = {"date", "time", "month", "year", "quarter", "period", "day", "week", "timestamp"}
_TARGET_REGRESSION_KEYWORDS = {
    "amount", "revenue", "sales", "cost", "price", "total", "sum", "count",
    "value", "balance", "quantity", "qty", "profit", "loss", "rate", "score",
    "age", "salary", "budget", "spend", "margin",
}
_TARGET_CLASSIFICATION_KEYWORDS = {
    "status", "type", "category", "flag", "label", "class", "group",
    "result", "outcome", "segment", "tier", "risk", "grade",
}


def detect_problem_type(columns: list[dict], target_col: str | None = None,
                        sample_data: list | None = None) -> dict:
    """
    Heuristically detect: regression / classification / time_series.
    Returns { "type": ..., "confidence": "high"|"medium"|"low", "reason": ... }

    Classification keywords on the target always win over date-column detection;
    time_series is only inferred when the target itself looks numeric/continuous.
    """
    col_names_lower = [c.get("name", "").lower() for c in columns]

    has_date = any(
        any(kw in n for kw in _DATE_KEYWORDS)
        or c.get("data_type", "").lower() in ("date", "datetime", "timestamp", "datetime2")
        for n, c in zip(col_names_lower, columns)
    )

    if target_col:
        tl = target_col.lower()

        # Classification keyword on target — wins unconditionally (even over date columns)
        if any(kw in tl for kw in _TARGET_CLASSIFICATION_KEYWORDS):
            return {"type": "classification", "confidence": "high",
                    "reason": f"Target column '{target_col}' name suggests a category/label."}

        if any(kw in tl for kw in _TARGET_REGRESSION_KEYWORDS):
            if has_date:
                return {"type": "time_series", "confidence": "medium",
                        "reason": f"Numeric target '{target_col}' with date columns detected."}
            return {"type": "regression", "confidence": "high",
                    "reason": f"Target column '{target_col}' name suggests a numeric measure."}

        # Fall back to data cardinality if available
        if sample_data:
            try:
                import pandas as pd
                df = pd.DataFrame(sample_data)
                if target_col in df.columns:
                    nuniq = df[target_col].nunique()
                    n = len(df)
                    if nuniq <= 20 or (n > 0 and nuniq / n < 0.05):
                        return {"type": "classification", "confidence": "medium",
                                "reason": f"Target has {nuniq} unique values — likely categorical."}
                    else:
                        if has_date:
                            return {"type": "time_series", "confidence": "medium",
                                    "reason": f"Numeric target with {nuniq} unique values + date column."}
                        return {"type": "regression", "confidence": "medium",
                                "reason": f"Target has {nuniq} unique values — likely continuous."}
            except Exception:
                pass

    if has_date:
        return {"type": "time_series", "confidence": "low",
                "reason": "Date-like columns detected; defaulting to time-series."}
    return {"type": "regression", "confidence": "low",
            "reason": "No strong signal; defaulting to regression."}


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df, target_col: str, problem_type: str,
               date_col: str | None = None):
    """
    Returns (X, y, feature_names, label_encoder_or_None, preprocessing_report).
    """
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import LabelEncoder

    report: list[str] = []
    df = df.copy()

    # Drop rows where target is null
    before = len(df)
    df = df.dropna(subset=[target_col])
    dropped = before - len(df)
    if dropped:
        report.append(f"Dropped {dropped} rows with null target.")

    # Encode target for classification
    le = None
    if problem_type == "classification":
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col].astype(str))

    # Feature columns — exclude target and date
    exclude = {target_col}
    if date_col:
        exclude.add(date_col)

    feat_cols = [c for c in df.columns if c not in exclude]
    X = df[feat_cols].copy()

    # Time-series lag features
    if problem_type == "time_series" and date_col and date_col in df.columns:
        try:
            df["_ts_sort"] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.sort_values("_ts_sort").reset_index(drop=True)
            df[target_col + "_lag1"] = df[target_col].shift(1)
            df[target_col + "_lag2"] = df[target_col].shift(2)
            df[target_col + "_lag3"] = df[target_col].shift(3)
            df = df.dropna(subset=[target_col + "_lag1"])
            feat_cols = [target_col + "_lag1", target_col + "_lag2", target_col + "_lag3"]
            X = df[feat_cols].copy()
            report.append("Created lag features (lag-1, lag-2, lag-3) for time-series.")
        except Exception as e:
            report.append(f"Time-series lag setup failed: {e}. Falling back to regular features.")

    y = df[target_col]

    # Handle categoricals
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
        report.append(f"One-hot encoded {len(cat_cols)} categorical column(s).")

    # Fill nulls
    null_counts = X.isnull().sum().sum()
    if null_counts:
        X = X.fillna(X.median(numeric_only=True))
        report.append(f"Filled {null_counts} null value(s) with column median.")

    # Drop non-numeric residuals
    X = X.select_dtypes(include=[np.number])
    feature_names = X.columns.tolist()

    report.append(f"Final feature set: {len(feature_names)} feature(s), {len(X)} rows.")

    return X, y, feature_names, le, report


# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING + EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def train_and_evaluate(X, y, model_keys: list[str], problem_type: str) -> list[dict]:
    """
    Train each model, evaluate, return list of result dicts sorted by primary metric.

    Uses a single train/test split shared across all models so the leaderboard
    is a fair apples-to-apples comparison.  Cross-val scores are computed
    separately on the full dataset for each model.

    Feature importances are extracted from the final estimator step when the
    model is wrapped in a StandardScaler Pipeline.
    """
    import numpy as np
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.metrics import (
        r2_score, mean_absolute_error, mean_squared_error,
        accuracy_score, f1_score, roc_auc_score
    )

    X_arr = X.values
    y_arr = y.values

    if len(X_arr) < 10:
        cv = 2
    elif len(X_arr) < 50:
        cv = 3
    else:
        cv = 5

    # One split, shared across all models
    X_train, X_test, y_train, y_test = train_test_split(
        X_arr, y_arr, test_size=0.2, random_state=42
    )

    feature_names = X.columns.tolist()
    results = []

    for key in model_keys:
        if key in ("exponential_smoothing", "lr_lag") and problem_type == "time_series":
            if key == "lr_lag":
                key = "linear_regression"
            else:
                result = _train_exp_smoothing(y_arr)
                if result:
                    results.append(result)
                continue

        model = _build_model(key, problem_type)
        if model is None:
            continue

        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            if problem_type in ("regression", "time_series"):
                r2   = float(r2_score(y_test, y_pred))
                mae  = float(mean_absolute_error(y_test, y_pred))
                rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
                cv_scores = cross_val_score(model, X_arr, y_arr, cv=cv,
                                            scoring="r2", error_score="raise")
                metrics = {
                    "r2":         round(r2, 4),
                    "mae":        round(mae, 4),
                    "rmse":       round(rmse, 4),
                    "cv_r2_mean": round(float(cv_scores.mean()), 4),
                    "cv_r2_std":  round(float(cv_scores.std()), 4),
                }
                primary = r2

            else:  # classification
                acc = float(accuracy_score(y_test, y_pred))
                f1  = float(f1_score(y_test, y_pred, average="weighted",
                                     zero_division=0))
                try:
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(X_test)
                        n_cls = proba.shape[1]
                        if n_cls == 2:
                            auc = float(roc_auc_score(y_test, proba[:, 1]))
                        else:
                            auc = float(roc_auc_score(y_test, proba,
                                                       multi_class="ovr",
                                                       average="weighted"))
                    else:
                        auc = None
                except Exception:
                    auc = None

                cv_scores = cross_val_score(model, X_arr, y_arr, cv=cv,
                                            scoring="accuracy", error_score="raise")
                metrics = {
                    "accuracy":    round(acc, 4),
                    "f1_weighted": round(f1, 4),
                    "auc":         round(auc, 4) if auc is not None else None,
                    "cv_acc_mean": round(float(cv_scores.mean()), 4),
                    "cv_acc_std":  round(float(cv_scores.std()), 4),
                }
                primary = acc

            importances = _get_importances(model, feature_names)

            results.append({
                "model_key":   key,
                "model_name":  ALL_MODELS.get(key, key),
                "metrics":     metrics,
                "primary":     primary,
                "importances": importances,
                "error":       None,
            })

        except Exception as e:
            results.append({
                "model_key":   key,
                "model_name":  ALL_MODELS.get(key, key),
                "metrics":     {},
                "primary":     -999,
                "importances": [],
                "error":       str(e),
            })

    results.sort(key=lambda r: r["primary"], reverse=True)
    return results


def _train_exp_smoothing(y_arr) -> dict | None:
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        import numpy as np
        n = len(y_arr)
        split = max(2, int(n * 0.8))
        train, test = y_arr[:split], y_arr[split:]
        if len(test) == 0:
            return None
        model = ExponentialSmoothing(train, trend="add", initialization_method="estimated")
        fit = model.fit()
        forecast = fit.forecast(len(test))
        from sklearn.metrics import mean_absolute_error, r2_score
        mae  = float(mean_absolute_error(test, forecast))
        rmse = float(np.sqrt(np.mean((test - forecast) ** 2)))
        r2   = float(r2_score(test, forecast))
        return {
            "model_key":   "exponential_smoothing",
            "model_name":  "Exponential Smoothing",
            "metrics":     {"r2": round(r2, 4), "mae": round(mae, 4),
                            "rmse": round(rmse, 4)},
            "primary":     r2,
            "importances": [],
            "error":       None,
        }
    except ImportError:
        return None
    except Exception as e:
        return {
            "model_key":   "exponential_smoothing",
            "model_name":  "Exponential Smoothing",
            "metrics":     {},
            "primary":     -999,
            "importances": [],
            "error":       str(e),
        }


def _get_importances(model, feature_names: list[str]) -> list[dict]:
    """
    Extract feature importances from an estimator or Pipeline(scaler, estimator).
    Pipelines are unwrapped to reach the final step.
    """
    try:
        from sklearn.pipeline import Pipeline
        estimator = model[-1] if isinstance(model, Pipeline) else model

        if hasattr(estimator, "feature_importances_"):
            imps = estimator.feature_importances_
            pairs = sorted(
                zip(feature_names, [float(v) for v in imps]),
                key=lambda x: x[1], reverse=True
            )
            return [{"feature": f, "importance": round(v, 4)} for f, v in pairs[:15]]

        if hasattr(estimator, "coef_"):
            coef = estimator.coef_
            if coef.ndim > 1:
                coef = coef[0]
            pairs = sorted(
                zip(feature_names, [abs(float(v)) for v in coef]),
                key=lambda x: x[1], reverse=True
            )
            return [{"feature": f, "importance": round(v, 4)} for f, v in pairs[:15]]
    except Exception:
        pass
    return []


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTIONS (top model)
# ─────────────────────────────────────────────────────────────────────────────

def get_predictions(X, y, best_model_key: str, problem_type: str,
                    le=None, n_samples: int = 50) -> list[dict]:
    """
    Train the best model on the full dataset, then predict on a held-out
    test split using the *same* random_state=42 / test_size=0.2 split as
    train_and_evaluate so the predictions are consistent with the reported
    metrics.
    """
    from sklearn.model_selection import train_test_split

    model = _build_model(best_model_key, problem_type)
    if model is None:
        return []

    X_arr = X.values
    y_arr = y.values

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_arr, y_arr, test_size=0.2, random_state=42
        )
        # Train on train split (mirrors train_and_evaluate); predict on test split
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        rows = []
        for actual, predicted in zip(y_test[:n_samples], y_pred[:n_samples]):
            if le is not None:
                actual_v    = le.inverse_transform([int(actual)])[0]
                predicted_v = le.inverse_transform([int(round(float(predicted)))])[0]
            else:
                actual_v    = round(float(actual), 4)
                predicted_v = round(float(predicted), 4)
            rows.append({"actual": actual_v, "predicted": predicted_v})
        return rows
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# CODE GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_code(
    schema: dict,
    target_table: str,
    target_col: str,
    feature_cols: list[str],
    problem_type: str,
    model_keys: list[str],
    mode: str = "data",                # "schema" or "data"
    db_source: str = "your_database",  # for the data-loading snippet
    date_col: str | None = None,
    joins: list[dict] | None = None,
) -> str:
    """
    Generate a self-contained, runnable Python ML script.

    This builder assembles the script line-by-line at column 0. No f-string
    templates with embedded indentation, no textwrap.dedent games. Every line
    starts at the correct indentation because it is written that way.

      mode="schema"  → synthetic-data fallback + SQLAlchemy example as a TODO
      mode="data"    → real SQLAlchemy snippet keyed to db_source

    Time-series:
      If problem_type == "time_series", preprocessing sorts by DATE_COLUMN
      (if provided) and builds lag-1/lag-2/lag-3 features as the only X cols.
      Models train on the lag features — the actual time-series setup, not
      plain regression on the raw features.

    Scale-sensitive models are emitted wrapped in a StandardScaler Pipeline
      so the generated script matches in-process behaviour exactly.
    """
    lines: list[str] = []
    add = lines.append

    is_clf = problem_type == "classification"
    is_ts  = problem_type == "time_series"

    # ── Imports ───────────────────────────────────────────────────────────────
    model_imports, model_training_blocks = _gen_model_code(model_keys, problem_type)

    imports: set[str] = {
        "import pandas as pd",
        "import numpy as np",
        "from sklearn.model_selection import train_test_split, cross_val_score",
    }
    if is_clf:
        imports.add("from sklearn.preprocessing import LabelEncoder")
        imports.add("from sklearn.metrics import accuracy_score, f1_score")
    else:
        imports.add("from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error")

    # Pipeline/StandardScaler needed if any scale-sensitive model is selected
    if any(k in _SCALE_SENSITIVE for k in model_keys):
        imports.add("from sklearn.pipeline import Pipeline")
        imports.add("from sklearn.preprocessing import StandardScaler")

    imports.update(model_imports)

    # ── Header docstring ──────────────────────────────────────────────────────
    add('"""')
    add('ML Studio  —  Auto-Generated Pipeline')
    add(f'Generated : {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    add(f'Problem   : {problem_type.replace("_", " ").title()}')
    add(f'Target    : {target_table}.{target_col}')
    add(f'Models    : {", ".join(ALL_MODELS.get(k, k) for k in model_keys)}')
    add('"""')
    add('')
    add('# ── Dependencies ─────────────────────────────────────────────────────────────')
    add('# pip install scikit-learn pandas numpy sqlalchemy')
    if "exponential_smoothing" in model_keys:
        add('# pip install statsmodels  # required for ExponentialSmoothing')
    add('')

    # ── Imports (sorted, stable order) ────────────────────────────────────────
    for line in sorted(imports):
        add(line)
    add('')

    # ── Config ────────────────────────────────────────────────────────────────
    short_target = _short_col(target_col)
    short_date   = _short_col(date_col) if date_col else None
    short_feats  = [_short_col(c) for c in feature_cols]

    add('# ── Config ───────────────────────────────────────────────────────────────────')
    add(f'TARGET_TABLE   = {target_table!r}')
    add(f'TARGET_COLUMN  = {short_target!r}')
    add(f'FEATURE_COLS   = {short_feats!r}')
    add(f'DATE_COLUMN    = {short_date!r}' if short_date else 'DATE_COLUMN    = None')
    add(f'PROBLEM_TYPE   = {problem_type!r}')
    add('TEST_SIZE      = 0.2')
    add('RANDOM_STATE   = 42')
    if joins:
        add('#')
        add(f'# Joined tables: {[j["table"] for j in joins]!r}')
    add('')

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    add('# ── 1. Load Data ─────────────────────────────────────────────────────────────')
    for line in _data_loading_lines(target_table, feature_cols, target_col,
                                    date_col, mode, db_source, joins or []):
        add(line)
    add('')

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    add('# ── 2. Preprocess ────────────────────────────────────────────────────────────')
    for line in _preprocess_lines(is_clf, is_ts):
        add(line)
    add('')

    if is_ts and not date_col:
        add('# NOTE: No DATE_COLUMN selected. The pipeline assumes rows are already in')
        add('#       chronological order. For accurate lag features, sort df by a date')
        add('#       column immediately after the Load Data block.')
        add('')

    # ── 3. Train / Evaluate ───────────────────────────────────────────────────
    add('# ── 3. Train / Evaluate ──────────────────────────────────────────────────────')
    add('X_train, X_test, y_train, y_test = train_test_split(')
    add('    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,')
    add(')')
    add('')
    add('results = []')
    add('')

    if model_training_blocks:
        for i, block in enumerate(model_training_blocks):
            for line in block:
                add(line)
            if i < len(model_training_blocks) - 1:
                add('')
    else:
        add('# (No models configured.)')
    add('')

    # ── 4. Leaderboard ────────────────────────────────────────────────────────
    add('# ── 4. Leaderboard ───────────────────────────────────────────────────────────')
    add('results.sort(key=lambda r: r["primary"], reverse=True)')
    add('print("\\n=== Model Leaderboard ===")')
    if is_clf:
        add('for r in results:')
        add('    print(f\'  {r["name"]:28s}  Accuracy={r.get("accuracy", float("nan")):.4f}  F1={r.get("f1", float("nan")):.4f}\')')
    else:
        add('for r in results:')
        add('    print(f\'  {r["name"]:28s}  R²={r.get("r2", float("nan")):.4f}  MAE={r.get("mae", float("nan")):.4f}\')')
    add('')

    # ── 5. Feature Importances ────────────────────────────────────────────────
    add('# ── 5. Best Model — Feature Importances ──────────────────────────────────────')
    add('best_name  = results[0]["name"]')
    add('best_model = results[0]["model"]')
    add('# Unwrap Pipeline to reach the fitted estimator')
    add('from sklearn.pipeline import Pipeline as _Pipeline')
    add('_est = best_model[-1] if isinstance(best_model, _Pipeline) else best_model')
    add('if hasattr(_est, "feature_importances_"):')
    add('    imps = pd.Series(_est.feature_importances_, index=feature_names)')
    add('    print("\\n=== Feature Importances — " + best_name + " ===")')
    add('    print(imps.sort_values(ascending=False).head(15).to_string())')
    add('elif hasattr(_est, "coef_"):')
    add('    coef = _est.coef_')
    add('    if getattr(coef, "ndim", 1) > 1:')
    add('        coef = coef[0]')
    add('    imps = pd.Series(np.abs(coef), index=feature_names)')
    add('    print("\\n=== Coefficient Magnitudes — " + best_name + " ===")')
    add('    print(imps.sort_values(ascending=False).head(15).to_string())')
    add('')
    add('print("\\nDone.")')

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# LINE BUILDERS  — every function returns a list of top-level Python lines.
# ─────────────────────────────────────────────────────────────────────────────

def _data_loading_lines(target_table: str, feature_cols: list[str],
                        target_col: str, date_col: str | None,
                        mode: str, db_source: str,
                        joins: list[dict]) -> list[str]:
    """Emit the `# ── 1. Load Data ──` block."""
    all_cols = list(feature_cols) + [target_col]
    if date_col and date_col not in all_cols:
        all_cols.append(date_col)

    _script_dialect = "sqlserver" if "sqlserver" in (db_source or "") else "ansi"
    try:
        sql_for_script = _build_select_sql(target_table, all_cols, joins,
                                           row_limit=1_000_000,
                                           dialect=_script_dialect)
    except Exception:
        col_list_sql = ", ".join(f'"{_short_col(c)}"' for c in all_cols)
        sql_for_script = f'SELECT {col_list_sql} FROM "{target_table}"'

    connect_hints = {
        "snowflake": (
            "# Snowflake example:\n"
            '# from sqlalchemy import create_engine\n'
            '# engine = create_engine("snowflake://<user>:<pass>@<account>/<db>/<schema>?warehouse=<wh>")'
        ),
        "sqlserver": (
            "# SQL Server example:\n"
            '# from sqlalchemy import create_engine\n'
            '# engine = create_engine("mssql+pyodbc://<user>:<pass>@<server>/<db>?driver=ODBC+Driver+17+for+SQL+Server")'
        ),
        "databricks": (
            "# Databricks example:\n"
            '# from sqlalchemy import create_engine\n'
            '# engine = create_engine("databricks://token:<token>@<host>:443/<catalog>?http_path=<path>")'
        ),
    }
    hint = connect_hints.get(db_source.split("_")[0], connect_hints["snowflake"])

    lines: list[str] = []

    if joins:
        lines.append(f'# Joining {len(joins) + 1} tables: '
                     + ", ".join([target_table] + [j["table"] for j in joins]))

    if mode == "data":
        for hint_line in hint.splitlines():
            lines.append(hint_line)
        lines.append('#')
        lines.append(f'# sql = {sql_for_script!r}')
        lines.append('# df  = pd.read_sql(sql, engine)')
        lines.append('')
        lines.append('# TODO: Replace the two lines below with your actual connection + query.')
        lines.append('raise RuntimeError(')
        lines.append('    "Data Mode: please wire up your database connection in the Load Data block."')
        lines.append(')')
        return lines

    # Schema mode: synthetic data so the script runs out-of-the-box.
    for hint_line in hint.splitlines():
        lines.append(hint_line)
    lines.append('#')
    lines.append(f'# sql = {sql_for_script!r}')
    lines.append('# df  = pd.read_sql(sql, engine)')
    lines.append('')
    lines.append('# --- Synthetic data (remove once your real query is wired up) ---')
    lines.append('np.random.seed(RANDOM_STATE)')
    lines.append('n = 500')
    lines.append('df = pd.DataFrame({')
    for col in feature_cols:
        lines.append(f'    {_short_col(col)!r}: np.random.randn(n),')
    lines.append(f'    {_short_col(target_col)!r}: np.random.randn(n),')
    if date_col:
        lines.append(f'    {_short_col(date_col)!r}: pd.date_range("2024-01-01", periods=n, freq="D"),')
    lines.append('})')
    return lines


def _preprocess_lines(is_clf: bool, is_ts: bool) -> list[str]:
    lines: list[str] = []
    lines.append('# Drop rows with a null target')
    lines.append('df = df.dropna(subset=[TARGET_COLUMN])')
    lines.append('')

    if is_clf:
        lines.append('# Encode target labels → integers (keep `le` for inverse_transform later)')
        lines.append('le = LabelEncoder()')
        lines.append('df[TARGET_COLUMN] = le.fit_transform(df[TARGET_COLUMN].astype(str))')
        lines.append('')

    if is_ts:
        lines.append('# Time-series: sort chronologically if a date column was selected')
        lines.append('if DATE_COLUMN:')
        lines.append('    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")')
        lines.append('    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)')
        lines.append('')
        lines.append('# Build lag features from the target itself')
        lines.append('lag_cols = []')
        lines.append('for lag in [1, 2, 3]:')
        lines.append('    col = f"{TARGET_COLUMN}_lag{lag}"')
        lines.append('    df[col] = df[TARGET_COLUMN].shift(lag)')
        lines.append('    lag_cols.append(col)')
        lines.append('df = df.dropna(subset=lag_cols).reset_index(drop=True)')
        lines.append('')
        lines.append('feature_names = lag_cols')
        lines.append('X = df[feature_names].copy()')
        lines.append('y = df[TARGET_COLUMN].copy()')
        lines.append('print(f"Prepared {len(X)} rows × {len(feature_names)} lag features.")')
        return lines

    lines.append('# Split features / target')
    lines.append('drop_cols = [TARGET_COLUMN] + ([DATE_COLUMN] if DATE_COLUMN else [])')
    lines.append('X = df.drop(columns=drop_cols, errors="ignore")')
    lines.append('y = df[TARGET_COLUMN]')
    lines.append('')
    lines.append('# One-hot encode categorical columns')
    lines.append('cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()')
    lines.append('if cat_cols:')
    lines.append('    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)')
    lines.append('')
    lines.append('# Fill numeric nulls with column median, then drop non-numeric residuals')
    lines.append('X = X.fillna(X.median(numeric_only=True))')
    lines.append('X = X.select_dtypes(include=[np.number])')
    lines.append('feature_names = X.columns.tolist()')
    lines.append('print(f"Prepared {len(X)} rows × {len(feature_names)} features.")')
    return lines


def _gen_model_code(model_keys: list[str], problem_type: str) -> tuple[set[str], list[list[str]]]:
    """
    Returns:
      imports — a set of import strings
      blocks  — a list of model-training blocks, each a list of top-level lines

    Scale-sensitive models are emitted as Pipeline(StandardScaler, model) to
    match the in-process _build_model behaviour exactly.
    """
    imports: set[str] = set()
    blocks: list[list[str]] = []
    is_clf = problem_type == "classification"

    for key in model_keys:
        if key == "exponential_smoothing":
            blocks.append(_exp_smoothing_lines())
            continue

        real_key = "linear_regression" if key == "lr_lag" else key

        cls, module = _model_class_and_module(real_key)
        if not cls:
            continue
        imports.add(f"from {module} import {cls}")

        display_name = ALL_MODELS.get(key, key)
        init_call    = _model_init(real_key, cls)

        # Wrap scale-sensitive models in a Pipeline in generated code
        if real_key in _SCALE_SENSITIVE:
            model_expr = f'Pipeline([("scaler", StandardScaler()), ("model", {init_call})])'
        else:
            model_expr = init_call

        block: list[str] = []
        block.append(f'# --- {display_name} ---')
        block.append(f'name = {display_name!r}')
        block.append(f'm = {model_expr}')
        block.append('m.fit(X_train, y_train)')
        block.append('y_pred = m.predict(X_test)')
        if is_clf:
            block.append('acc = accuracy_score(y_test, y_pred)')
            block.append('f1  = f1_score(y_test, y_pred, average="weighted", zero_division=0)')
            block.append('print(f"  {name}: Accuracy={acc:.4f}  F1={f1:.4f}")')
            block.append('results.append({"name": name, "model": m, "primary": acc, "accuracy": acc, "f1": f1})')
        else:
            block.append('r2  = r2_score(y_test, y_pred)')
            block.append('mae = mean_absolute_error(y_test, y_pred)')
            block.append('print(f"  {name}: R\u00b2={r2:.4f}  MAE={mae:.4f}")')
            block.append('results.append({"name": name, "model": m, "primary": r2, "r2": r2, "mae": mae})')
        blocks.append(block)

    return imports, blocks


def _model_init(real_key: str, cls: str) -> str:
    """Return the constructor call string for the given model key."""
    if real_key == "lasso":
        return f"{cls}(max_iter=5000)"
    if real_key == "elastic_net":
        return f"{cls}(max_iter=5000)"
    if real_key == "svc":
        return f"{cls}(kernel='rbf', probability=True, random_state=RANDOM_STATE)"
    if real_key == "svr":
        return f"{cls}(kernel='rbf')"
    if real_key == "logistic_regression":
        return f"{cls}(max_iter=1000, random_state=RANDOM_STATE)"
    if real_key in ("knn_regressor", "knn_classifier"):
        return f"{cls}(n_neighbors=5)"
    if real_key in ("linear_regression", "ridge", "gaussian_nb"):
        return f"{cls}()"
    if real_key in ("random_forest_regressor", "random_forest_classifier",
                    "gradient_boosting_regressor", "gradient_boosting_classifier",
                    "extra_trees_regressor", "extra_trees_classifier",
                    "adaboost_classifier"):
        return f"{cls}(n_estimators=100, random_state=RANDOM_STATE)"
    return f"{cls}(random_state=RANDOM_STATE)"


def _model_class_and_module(key: str) -> tuple[str, str]:
    mapping = {
        "linear_regression":            ("LinearRegression",          "sklearn.linear_model"),
        "ridge":                        ("Ridge",                     "sklearn.linear_model"),
        "lasso":                        ("Lasso",                     "sklearn.linear_model"),
        "elastic_net":                  ("ElasticNet",                "sklearn.linear_model"),
        "logistic_regression":          ("LogisticRegression",        "sklearn.linear_model"),
        "random_forest_regressor":      ("RandomForestRegressor",     "sklearn.ensemble"),
        "random_forest_classifier":     ("RandomForestClassifier",    "sklearn.ensemble"),
        "gradient_boosting_regressor":  ("GradientBoostingRegressor", "sklearn.ensemble"),
        "gradient_boosting_classifier": ("GradientBoostingClassifier","sklearn.ensemble"),
        "extra_trees_regressor":        ("ExtraTreesRegressor",       "sklearn.ensemble"),
        "extra_trees_classifier":       ("ExtraTreesClassifier",      "sklearn.ensemble"),
        "adaboost_classifier":          ("AdaBoostClassifier",        "sklearn.ensemble"),
        "decision_tree_regressor":      ("DecisionTreeRegressor",     "sklearn.tree"),
        "decision_tree_classifier":     ("DecisionTreeClassifier",    "sklearn.tree"),
        "knn_regressor":                ("KNeighborsRegressor",       "sklearn.neighbors"),
        "knn_classifier":               ("KNeighborsClassifier",      "sklearn.neighbors"),
        "svr":                          ("SVR",                       "sklearn.svm"),
        "svc":                          ("SVC",                       "sklearn.svm"),
        "gaussian_nb":                  ("GaussianNB",                "sklearn.naive_bayes"),
    }
    return mapping.get(key, ("", ""))


def _exp_smoothing_lines() -> list[str]:
    return [
        '# --- Exponential Smoothing ---',
        'try:',
        '    from statsmodels.tsa.holtwinters import ExponentialSmoothing as _ES',
        '    name  = "Exponential Smoothing"',
        '    m_es  = _ES(y_train, trend="add", initialization_method="estimated").fit()',
        '    y_pred_es = np.asarray(m_es.forecast(len(y_test)))',
        '    r2  = r2_score(y_test, y_pred_es)',
        '    mae = mean_absolute_error(y_test, y_pred_es)',
        '    print(f"  {name}: R\u00b2={r2:.4f}  MAE={mae:.4f}")',
        '    results.append({"name": name, "model": m_es, "primary": r2, "r2": r2, "mae": mae})',
        'except ImportError:',
        '    print("  Exponential Smoothing: skipped (statsmodels not installed)")',
        'except Exception as _es_err:',
        '    print(f"  Exponential Smoothing: failed — {_es_err}")',
    ]


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA-ONLY ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

def schema_mode(
    schema: dict,
    target_table: str,
    target_col: str,
    feature_cols: list[str],
    model_keys: list[str],
    date_col: str | None = None,
    joins: list[dict] | None = None,
) -> dict:
    """
    Schema mode — no data. Returns { problem_detection, code, ... }.

    `joins` is an optional list of join specs:
      [{ "table": "Dim Doctor",
         "type":  "LEFT",
         "left_table":  "Fact Billing",
         "left_col":    "Doctor Key",
         "right_col":   "Doctor Key" }, ...]

    Columns from all joined tables are included in problem-type detection so
    that target columns originating from a joined table are handled correctly.
    """
    joins = joins or []

    # Collect columns from all tables referenced in the query (target + joins)
    all_table_names = {target_table} | {j["table"] for j in joins}
    all_cols: list[dict] = []
    for tbl in schema.get("tables", []):
        if tbl["name"] in all_table_names:
            all_cols.extend(tbl.get("columns", []))

    detection = detect_problem_type(all_cols, target_col)
    problem_type = detection["type"]

    code = generate_code(
        schema=schema,
        target_table=target_table,
        target_col=target_col,
        feature_cols=feature_cols,
        problem_type=problem_type,
        model_keys=model_keys,
        mode="schema",
        date_col=date_col,
        joins=joins,
    )

    return {
        "mode":              "schema",
        "problem_type":      problem_type,
        "problem_detection": detection,
        "model_keys":        model_keys,
        "feature_cols":      feature_cols,
        "target_col":        target_col,
        "target_table":      target_table,
        "joins":             joins,
        "code":              code,
    }


# ─────────────────────────────────────────────────────────────────────────────
# DATA-MODE ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

def data_mode(
    db_session_id: str,
    target_table: str,
    target_col: str,
    feature_cols: list[str],
    model_keys: list[str],
    schema: dict | None = None,
    date_col: str | None = None,
    row_limit: int = 5000,
    joins: list[dict] | None = None,
) -> dict:
    """
    Data mode — fetch → preprocess → train → evaluate → return results + code.

    Supports multi-table joins via the `joins` parameter (see schema_mode).
    Feature/target/date columns may be prefixed with "TableName." when they
    come from a joined table; unprefixed names are treated as belonging to
    the target table.
    """
    import db_connector as dbc
    import pandas as pd

    joins = joins or []

    # ── Detect dialect from the DB session ────────────────────────────────────
    db_dialect = "ansi"
    try:
        sess = dbc.get_session(db_session_id)
        src  = (sess or {}).get("source", "")
        if "sqlserver" in src:
            db_dialect = "sqlserver"
        elif "snowflake" in src:
            db_dialect = "snowflake"
        elif "databricks" in src:
            db_dialect = "databricks"
    except Exception:
        pass

    # ── 1. Build + execute the SELECT ─────────────────────────────────────────
    all_cols = list(dict.fromkeys(feature_cols + [target_col]))
    if date_col and date_col not in all_cols:
        all_cols.append(date_col)

    try:
        sql = _build_select_sql(target_table, all_cols, joins, row_limit, db_dialect)
    except Exception as e:
        return {"error": f"Failed to build query: {e}"}

    try:
        fetch_result = dbc.execute_query(db_session_id, sql, max_rows=row_limit)
    except Exception as e:
        return {"error": f"Query execution failed: {e}"}

    columns_fetched = fetch_result.get("columns", [])
    rows_fetched    = fetch_result.get("rows", [])

    if not rows_fetched:
        return {"error": f"No rows returned. Check table/column names and join keys. SQL used:\n{sql}"}

    df = pd.DataFrame(rows_fetched, columns=columns_fetched)

    target_short = _short_col(target_col)
    date_short   = _short_col(date_col) if date_col else None
    feat_shorts  = [_short_col(c) for c in feature_cols]

    # ── 2. Detect problem type ────────────────────────────────────────────────
    # Pull column metadata from all tables involved in the query
    all_table_names = {target_table} | {j["table"] for j in joins}
    col_metas: list[dict] = []
    for tbl in (schema or {}).get("tables", []):
        if tbl["name"] in all_table_names:
            col_metas.extend(tbl.get("columns", []))

    detection    = detect_problem_type(col_metas, target_short, rows_fetched[:100])
    problem_type = detection["type"]

    # ── 3. Preprocess ─────────────────────────────────────────────────────────
    try:
        keep = [c for c in (feat_shorts + [target_short] +
                            ([date_short] if date_short else [])) if c in df.columns]
        df = df[keep]
        X, y, feature_names, le, preprocess_report = preprocess(
            df, target_short, problem_type, date_short
        )
    except Exception as e:
        return {"error": f"Preprocessing failed: {e}"}

    if len(X) < 5:
        return {"error": f"Too few usable rows ({len(X)}) after preprocessing."}

    # ── 4. Train + evaluate ───────────────────────────────────────────────────
    try:
        model_results = train_and_evaluate(X, y, model_keys, problem_type)
    except Exception as e:
        return {"error": f"Training failed: {e}"}

    # ── 5. Sample predictions from best model ────────────────────────────────
    best_key    = model_results[0]["model_key"] if model_results else None
    predictions = []
    if best_key:
        predictions = get_predictions(X, y, best_key, problem_type, le, n_samples=50)

    # ── 6. Code generation ────────────────────────────────────────────────────
    db_source = schema.get("model_name", "your_database") if schema else "db"

    code = generate_code(
        schema=schema or {},
        target_table=target_table,
        target_col=target_col,
        feature_cols=feature_cols,
        problem_type=problem_type,
        model_keys=model_keys,
        mode="data",
        db_source=db_source,
        date_col=date_col,
        joins=joins,
    )

    return {
        "mode":              "data",
        "problem_type":      problem_type,
        "problem_detection": detection,
        "model_keys":        model_keys,
        "feature_cols":      feature_names,
        "target_col":        target_col,
        "target_table":      target_table,
        "joins":             joins,
        "row_count":         len(df),
        "usable_rows":       len(X),
        "preprocess_report": preprocess_report,
        "model_results":     model_results,
        "best_model":        best_key,
        "best_model_name":   ALL_MODELS.get(best_key, best_key) if best_key else None,
        "predictions":       predictions,
        "executed_sql":      sql,
        "code":              code,
    }


# ─────────────────────────────────────────────────────────────────────────────
# JOIN SUPPORT — SQL builder + helpers
# ─────────────────────────────────────────────────────────────────────────────

def _short_col(col: str) -> str:
    """'Dim Doctor.Full Name' → 'Full Name'; 'Plain Col' → 'Plain Col'."""
    if col is None:
        return None
    return col.split(".", 1)[-1] if "." in col else col


def _split_col(col: str, default_table: str) -> tuple[str, str]:
    """'Dim Doctor.Full Name' → ('Dim Doctor', 'Full Name').
       'Plain Col' → (default_table, 'Plain Col')."""
    if "." in col:
        left, right = col.split(".", 1)
        return left, right
    return default_table, col


def _build_select_sql(target_table: str, cols: list[str],
                      joins: list[dict], row_limit: int,
                      dialect: str = "ansi") -> str:
    """
    Assemble a SQL SELECT with optional LEFT/INNER JOINs.

    Uses ANSI double-quoted identifiers — compatible with Snowflake,
    Databricks, Postgres, and SQL Server (in default QUOTED_IDENTIFIER mode).

    Row-limit syntax is dialect-specific:
      SQL Server  → SELECT TOP n  (LIMIT is invalid)
      Snowflake   → LIMIT n
      Databricks  → LIMIT n
      ansi/other  → LIMIT n
    """
    table_aliases: dict[str, str] = {target_table: "t0"}
    for i, j in enumerate(joins, start=1):
        tbl = j.get("table")
        if not tbl:
            raise ValueError(f"Join #{i} missing 'table' field.")
        if tbl not in table_aliases:
            table_aliases[tbl] = f"t{i}"

    select_parts = []
    for c in cols:
        tbl, short = _split_col(c, target_table)
        alias = table_aliases.get(tbl)
        if alias is None:
            raise ValueError(
                f"Column '{c}' references table '{tbl}', which is not the "
                f"target table and not in the join list."
            )
        select_parts.append(f'{alias}."{short}" AS "{short}"')

    select_list = ", ".join(select_parts)

    from_clause = f'"{target_table}" AS t0'
    for j in joins:
        right_tbl    = j["table"]
        join_type    = (j.get("type") or "LEFT").upper()
        if join_type not in ("LEFT", "INNER"):
            join_type = "LEFT"
        left_tbl_raw = j.get("left_table") or target_table
        left_col     = j.get("left_col")
        right_col    = j.get("right_col")
        if not left_col or not right_col:
            raise ValueError(f"Join on '{right_tbl}' missing left_col or right_col.")
        left_alias  = table_aliases.get(left_tbl_raw)
        right_alias = table_aliases[right_tbl]
        if left_alias is None:
            raise ValueError(
                f"Join on '{right_tbl}' references left_table '{left_tbl_raw}' "
                f"that is not part of the join graph."
            )
        from_clause += (
            f' {join_type} JOIN "{right_tbl}" AS {right_alias} '
            f'ON {left_alias}."{left_col}" = {right_alias}."{right_col}"'
        )

    if dialect == "sqlserver":
        return f'SELECT TOP {int(row_limit)} {select_list} FROM {from_clause}'
    return f'SELECT {select_list} FROM {from_clause} LIMIT {int(row_limit)}'