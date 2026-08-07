"""
=====================================================================
Predicting BAF-Hg (Bioaccumulation Factor for Mercury in Earthworms)
Dataset: Earthworm_bioacc_Main_data_set_2019_10_14.xlsx

Feature selection comparison across 5 methods:
  1. Random Forest (RF) built-in importance
  2. XGBoost (XGB) built-in importance
  3. RF-SHAP (TreeExplainer on RF, 100 random instances)
  4. XGB-SHAP (TreeExplainer on XGB, 100 random instances)
  5. Highly Variable Gene Selection (HVGS) - variance-based ranking
  6. Spearman correlation with target

For HVGS and Spearman (no built-in model), RF is used as the
downstream estimator for cross-validation.

Workflow per method:
  - Rank all features by the method's own metric
  - Select top 8 -> cross-validate (RF, 5-fold R2) -> "CV8"
  - Remove the single highest-ranked feature from the FULL feature
    set -> refit method on this reduced set -> select new top 7
  - Save comparison table to result.csv

SHAP version assumed: 0.48.0
=====================================================================
"""

import pandas as pd
import numpy as np
import shap
from scipy.stats import spearmanr
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# =====================================================================
# 1. Load data
# =====================================================================
FILE_PATH = "Earthworm_bioacc_Main_data_set_2019_10_14.xlsx"
df = pd.read_excel(FILE_PATH, sheet_name="Main data sheet")

print("=== Full dataset shape ===")
print(df.shape)

# =====================================================================
# 2. Keep only rows where the target (BAF-Hg) is available
# =====================================================================
target_col = "BAF-Hg"
df = df[df[target_col].notna()].copy()

print("\n=== Dataset shape after dropping missing target rows ===")
print(df.shape)

print("\n=== Target (BAF-Hg) distribution (raw) ===")
print(df[target_col].describe())

# =====================================================================
# 3. Feature engineering
#    - Exclude Soil-Hg / EW-Hg (target leakage: BAF-Hg = EW-Hg / Soil-Hg)
#    - Exclude other metals' Soil-*/EW-*/BAF-* columns (unrelated to Hg)
# =====================================================================
categorical_features = [
    "Metal source",
    "EW Family",
    "EW Genera",
    "Ecophysiological group",
    "Soil analysis method",
    "Soil Extraction/digest",
]

numeric_features_raw = ["%SOM", "pH", "N", "Year"]


def parse_uptake_days(val):
    """Convert mixed uptake-period strings (e.g. '28 days', 'Life',
    '6 weeks') into numeric days. 'Life' -> NaN (median-imputed later)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if "life" in s:
        return np.nan
    s = s.replace("days", "").replace("day", "")
    s = s.replace("weeks", "w").replace("week", "w")
    s = s.strip()
    try:
        if "w" in s:
            return float(s.replace("w", "").strip()) * 7
        if "hr" in s:
            return float(s.replace("hr", "").strip()) / 24
        return float(s)
    except ValueError:
        return np.nan


df["uptake_days"] = df["uptake period"].apply(parse_uptake_days)
numeric_features = numeric_features_raw + ["uptake_days"]

# Normalize inconsistent categorical labels
for col in categorical_features:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"nan": np.nan, "none": np.nan})
    )

eco_map = {
    "endogeic  nicodrilus aka aporrectodea caliginosa": "endogeic",
    "endogeic aka aporrectodea caliginosa": "endogeic",
    "don't know": np.nan,
    "difficult to detremine": np.nan,
}
df["Ecophysiological group"] = df["Ecophysiological group"].replace(eco_map)

print("\n=== Predictor dtypes (before encoding) ===")
use_cols = categorical_features + numeric_features + [target_col]
print(df[use_cols].dtypes)

# Log-transform target (right-skewed ratio)
df["log_BAF_Hg"] = np.log1p(df[target_col])

print("\n=== Target (log1p BAF-Hg) distribution ===")
print(df["log_BAF_Hg"].describe())

X_raw = df[categorical_features + numeric_features]
y = df["log_BAF_Hg"].values

# =====================================================================
# 4. Preprocessing (no scaling): median impute numeric,
#    most-frequent impute + one-hot encode categorical
# =====================================================================
numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median"))])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

X_encoded = preprocessor.fit_transform(X_raw)
if hasattr(X_encoded, "toarray"):
    X_encoded = X_encoded.toarray()

ohe_names = preprocessor.named_transformers_["cat"].named_steps["onehot"] \
    .get_feature_names_out(categorical_features)
feature_names = numeric_features + list(ohe_names)

X_df = pd.DataFrame(X_encoded, columns=feature_names)

print("\n=== Encoded feature matrix shape ===")
print(X_df.shape)

# =====================================================================
# 5. Helper: cross-validated R2 using RF on a given feature subset
# =====================================================================
def cv_r2_rf(X_subset, y_target, n_splits=5):
    rf = RandomForestRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    )
    scores = cross_val_score(
        rf, X_subset, y_target,
        cv=KFold(n_splits, shuffle=True, random_state=RANDOM_STATE),
        scoring="r2",
    )
    return scores.mean()


# =====================================================================
# 6. Fit base models on full feature set (for RF / XGB / SHAP methods)
# =====================================================================
rf_full = RandomForestRegressor(
    n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
).fit(X_df, y)

xgb_full = XGBRegressor(
    n_estimators=300, random_state=RANDOM_STATE,
    verbosity=0, n_jobs=-1
).fit(X_df, y)

# 100 randomly selected instances for SHAP (as specified)
n_shap = min(100, X_df.shape[0])
shap_idx = np.random.RandomState(RANDOM_STATE).choice(
    X_df.shape[0], size=n_shap, replace=False
)
X_shap_sample = X_df.iloc[shap_idx]

rf_explainer = shap.TreeExplainer(rf_full)
rf_shap_values = rf_explainer.shap_values(X_shap_sample)

xgb_explainer = shap.TreeExplainer(xgb_full)
xgb_shap_values = xgb_explainer.shap_values(X_shap_sample)

# =====================================================================
# 7. Ranking functions per method (return Series: feature -> score, desc)
# =====================================================================
def rank_rf(X_subset, y_target):
    model = RandomForestRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_subset, y_target)
    return pd.Series(model.feature_importances_, index=X_subset.columns) \
        .sort_values(ascending=False)


def rank_xgb(X_subset, y_target):
    model = XGBRegressor(
        n_estimators=300, random_state=RANDOM_STATE,
        verbosity=0, n_jobs=-1
    ).fit(X_subset, y_target)
    return pd.Series(model.feature_importances_, index=X_subset.columns) \
        .sort_values(ascending=False)


def rank_rf_shap(X_subset, y_target):
    model = RandomForestRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_subset, y_target)
    n = min(100, X_subset.shape[0])
    idx = np.random.RandomState(RANDOM_STATE).choice(
        X_subset.shape[0], size=n, replace=False
    )
    sample = X_subset.iloc[idx]
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(sample)
    mean_abs = np.abs(sv).mean(axis=0)
    return pd.Series(mean_abs, index=X_subset.columns) \
        .sort_values(ascending=False)


def rank_xgb_shap(X_subset, y_target):
    model = XGBRegressor(
        n_estimators=300, random_state=RANDOM_STATE,
        verbosity=0, n_jobs=-1
    ).fit(X_subset, y_target)
    n = min(100, X_subset.shape[0])
    idx = np.random.RandomState(RANDOM_STATE).choice(
        X_subset.shape[0], size=n, replace=False
    )
    sample = X_subset.iloc[idx]
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(sample)
    mean_abs = np.abs(sv).mean(axis=0)
    return pd.Series(mean_abs, index=X_subset.columns) \
        .sort_values(ascending=False)


def rank_hvgs(X_subset, y_target):
    """Highly Variable Gene Selection analogue: rank features purely
    by their variance (no target used), a common HVGS-style approach."""
    variances = X_subset.var(axis=0)
    return variances.sort_values(ascending=False)


def rank_spearman(X_subset, y_target):
    """Rank features by absolute Spearman correlation with target."""
    corrs = {}
    for col in X_subset.columns:
        rho, _ = spearmanr(X_subset[col], y_target)
        corrs[col] = abs(rho) if not np.isnan(rho) else 0.0
    return pd.Series(corrs).sort_values(ascending=False)


# =====================================================================
# 8. Run each method: rank on full set -> top 8 -> CV8
#    -> drop top-1 feature from FULL set -> re-rank -> top 7
# =====================================================================
methods = {
    "RF": rank_rf,
    "XGB": rank_xgb,
    "RF-SHAP": rank_rf_shap,
    "XGB-SHAP": rank_xgb_shap,
    "HVGS": rank_hvgs,
    "Spearman": rank_spearman,
}

summary_rows = []

for method_name, rank_func in methods.items():
    print(f"\n===== Method: {method_name} =====")

    # --- Rank on full feature set ---
    ranking_full = rank_func(X_df, y)
    top8_features = list(ranking_full.index[:8])
    print("Top 8 features:", top8_features)

    # --- Cross-validate using top 8 features (RF as CV estimator) ---
    cv8_r2 = cv_r2_rf(X_df[top8_features], y)
    print(f"CV8 R2 (5-fold RF): {cv8_r2:.4f}")

    # --- Remove the single highest feature from the FULL feature set ---
    highest_feature = ranking_full.index[0]
    reduced_features = [f for f in feature_names if f != highest_feature]
    X_reduced = X_df[reduced_features]

    # --- Re-fit method on reduced dataset, select new top 7 ---
    ranking_reduced = rank_func(X_reduced, y)
    top7_features = list(ranking_reduced.index[:7])
    print(f"Removed feature: {highest_feature}")
    print("Top 7 features (reduced set):", top7_features)

    summary_rows.append({
        "method": method_name,
        "CV8_R2": round(cv8_r2, 4),
        "top8_features": ", ".join(top8_features),
        "top7_features": ", ".join(top7_features),
    })

# =====================================================================
# 9. Summary table -> result.csv
# =====================================================================
summary_df = pd.DataFrame(summary_rows,
                           columns=["method", "CV8_R2", "top8_features", "top7_features"])

print("\n=== Summary Table ===")
print(summary_df.to_string(index=False))

summary_df.to_csv("result.csv", index=False)
print("\nSaved summary table to result.csv")