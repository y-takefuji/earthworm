"""
=====================================================================
Predicting BAF-Hg (Bioaccumulation Factor for Mercury in Earthworms)
Dataset: Earthworm_bioacc_Main_data_set_2019_10_14.xlsx

Feature selection comparison across 6 methods:
  1. Random Forest (RF) built-in importance
  2. XGBoost (XGB) built-in importance
  3. RF-SHAP (TreeExplainer on RF, 100 random instances)
  4. XGB-SHAP (TreeExplainer on XGB, 100 random instances)
  5. Highly Variable Gene Selection (HVGS) - variance-based ranking
  6. Spearman correlation with target

For HVGS and Spearman (no built-in model), RF is used as the
downstream estimator for cross-validation.

Leave-top-feature-out (LTFO) with graded cut points n = 9, 8, 7:
  - Rank all features by the method's own metric (full set)
  - Top n features -> 5-fold CV R2 (RF)  (single accuracy per n)
  - Remove the single highest-ranked feature from the FULL set,
    refit the method on the reduced set, and select top n-1 features
  - Exact position rate (EPR):
      the proportion of the n-1 retained features whose rank position
      in the top (n-1) list equals their position in the top n list
      minus 1 (i.e., an orderly contraction gives EPR = 1.0)
  - The procedure is repeated 10 times (different seeds); R2 is the
    mean with a t-distribution 95% CI; EPR is the mean over runs
  - Output table (result.csv):
      n, method, R2, 95%CI [low high], top n features,
      top n-1 features, exact position rate

SHAP version assumed: 0.48.0
=====================================================================
"""

import warnings
from collections import Counter

import pandas as pd
import numpy as np
import shap
from scipy import stats
from scipy.stats import spearmanr
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

BASE_SEED = 42
N_RUNS = 10
SEEDS = [BASE_SEED + i for i in range(N_RUNS)]
N_ESTIMATORS = 100
N_SHAP = 100
N_SPLITS = 5
CUT_POINTS = [9, 8, 7]          # graded cut points n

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
# 5. Helpers
# =====================================================================
def make_rf(seed):
    return RandomForestRegressor(
        n_estimators=N_ESTIMATORS, random_state=seed, n_jobs=-1
    )


def make_xgb(seed):
    return XGBRegressor(
        n_estimators=N_ESTIMATORS, random_state=seed,
        verbosity=0, n_jobs=-1
    )


def cv_r2_rf(X_subset, y_target, seed, n_splits=N_SPLITS):
    """Cross-validated R2 (mean over folds) using RF on a feature subset."""
    scores = cross_val_score(
        make_rf(seed), X_subset, y_target,
        cv=KFold(n_splits, shuffle=True, random_state=seed),
        scoring="r2",
    )
    return scores.mean()


def shap_sample(X_subset, seed):
    n = min(N_SHAP, X_subset.shape[0])
    idx = np.random.RandomState(seed).choice(
        X_subset.shape[0], size=n, replace=False
    )
    return X_subset.iloc[idx]


def mean_ci95(values):
    """Mean and 95% CI (t-distribution)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean = v.mean()
    if n > 1:
        sem = v.std(ddof=1) / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n - 1)
        lo, hi = mean - t_crit * sem, mean + t_crit * sem
    else:
        lo = hi = mean
    return mean, lo, hi


def sig3(x):
    """Format a number with 3 significant digits."""
    x = float(x)
    if x == 0 or np.isnan(x):
        return "0" if x == 0 else "nan"
    digits = max(0, 2 - int(np.floor(np.log10(abs(x)))))
    return f"{round(x, digits):.{digits}f}"


def exact_position_rate(top_n, top_n_minus_1):
    """Exact position rate (EPR).

    top_n         : ordered list of n features (full set)
    top_n_minus_1 : ordered list of n-1 features (after removing the
                    top-ranked feature and re-fitting)

    After removing the top-ranked feature, an orderly contraction means
    that top_n[1:] == top_n_minus_1 (each remaining feature moves up by
    exactly one position). EPR is the fraction of the n-1 positions
    where this holds:
        EPR = (1/(n-1)) * sum_{i=1}^{n-1} [ top_n[i] == top_n_minus_1[i-1] ]
    EPR = 1.0 -> perfectly consistent; 0.0 -> no feature in its
    expected position.
    """
    expected = list(top_n[1:])
    observed = list(top_n_minus_1)
    k = len(observed)
    if k == 0:
        return np.nan
    matches = sum(1 for i in range(k) if expected[i] == observed[i])
    return matches / k


# =====================================================================
# 6. Ranking functions per method
#    Return Series: feature -> score, sorted descending
# =====================================================================
def rank_rf(X_subset, y_target, seed):
    model = make_rf(seed).fit(X_subset, y_target)
    return pd.Series(model.feature_importances_, index=X_subset.columns) \
        .sort_values(ascending=False)


def rank_xgb(X_subset, y_target, seed):
    model = make_xgb(seed).fit(X_subset, y_target)
    return pd.Series(model.feature_importances_, index=X_subset.columns) \
        .sort_values(ascending=False)


def rank_rf_shap(X_subset, y_target, seed):
    model = make_rf(seed).fit(X_subset, y_target)
    sample = shap_sample(X_subset, seed)
    sv = shap.TreeExplainer(model).shap_values(sample)
    mean_abs = np.abs(sv).mean(axis=0)
    return pd.Series(mean_abs, index=X_subset.columns) \
        .sort_values(ascending=False)


def rank_xgb_shap(X_subset, y_target, seed):
    model = make_xgb(seed).fit(X_subset, y_target)
    sample = shap_sample(X_subset, seed)
    sv = shap.TreeExplainer(model).shap_values(sample)
    mean_abs = np.abs(sv).mean(axis=0)
    return pd.Series(mean_abs, index=X_subset.columns) \
        .sort_values(ascending=False)


def rank_hvgs(X_subset, y_target, seed):
    """Highly Variable Gene Selection analogue: rank features purely
    by their variance (no target used)."""
    variances = X_subset.var(axis=0)
    return variances.sort_values(ascending=False)


def rank_spearman(X_subset, y_target, seed):
    """Rank features by absolute Spearman correlation with target."""
    corrs = {}
    for col in X_subset.columns:
        rho, _ = spearmanr(X_subset[col], y_target)
        corrs[col] = abs(rho) if not np.isnan(rho) else 0.0
    return pd.Series(corrs).sort_values(ascending=False)


methods = {
    "RF": rank_rf,
    "XGB": rank_xgb,
    "RF-SHAP": rank_rf_shap,
    "XGB-SHAP": rank_xgb_shap,
    "HVGS": rank_hvgs,
    "Spearman": rank_spearman,
}

# =====================================================================
# 7. Run each method 10 times, for each cut point n = 9, 8, 7
#    The full-set and reduced-set rankings are computed once per
#    (seed, method); top-n and top-(n-1) are prefixes of these rankings.
# =====================================================================
results = {
    (n, m): {"r2": [], "topn": [], "topn1": [], "epr": []}
    for n in CUT_POINTS for m in methods
}

max_n = max(CUT_POINTS)

for seed in SEEDS:
    for method_name, rank_func in methods.items():
        # --- Rank on full feature set ---
        ranking_full = rank_func(X_df, y, seed)
        full_order = list(ranking_full.index)

        # --- Remove the single highest feature from the FULL set ---
        highest_feature = full_order[0]
        reduced_features = [f for f in feature_names if f != highest_feature]
        X_reduced = X_df[reduced_features]

        # --- Re-fit method on reduced dataset ---
        ranking_reduced = rank_func(X_reduced, y, seed)
        reduced_order = list(ranking_reduced.index)

        for n in CUT_POINTS:
            top_n = full_order[:n]
            top_n1 = reduced_order[:n - 1]

            # Single target prediction accuracy: CV R2 of the top n
            r2_n = cv_r2_rf(X_df[top_n], y, seed)

            # Exact position rate
            epr = exact_position_rate(top_n, top_n1)

            key = (n, method_name)
            results[key]["r2"].append(r2_n)
            results[key]["topn"].append(tuple(top_n))
            results[key]["topn1"].append(tuple(top_n1))
            results[key]["epr"].append(epr)

    print(f"Completed repetition with seed {seed}")

# =====================================================================
# 8. Final table -> result.csv (3 significant digits)
#    Columns: n, method, R2, 95%CI [low high], top n features,
#             top n-1 features, exact position rate
#    Feature sets = most frequent ordered set across the 10 repetitions
#    Exact position rate = mean over the 10 repetitions
# =====================================================================
rows = []
for n in CUT_POINTS:
    for method_name in methods:
        r = results[(n, method_name)]
        mean_r2, lo, hi = mean_ci95(r["r2"])
        topn = Counter(r["topn"]).most_common(1)[0][0]
        topn1 = Counter(r["topn1"]).most_common(1)[0][0]
        mean_epr = float(np.nanmean(r["epr"]))

        rows.append({
            "n": n,
            "method": method_name,
            "R2": sig3(mean_r2),
            "95%CI [low high]": f"[{sig3(lo)} {sig3(hi)}]",
            f"top n features": ", ".join(topn),
            f"top n-1 features": ", ".join(topn1),
            "exact position rate": sig3(mean_epr),
        })

result_df = pd.DataFrame(rows, columns=[
    "n", "method", "R2", "95%CI [low high]",
    "top n features", "top n-1 features", "exact position rate",
])

pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 300)
print("\n=== Result Table ===")
print(result_df.to_string(index=False))

result_df.to_csv("result.csv", index=False)
print("\nSaved result table to result.csv")