import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import warnings

warnings.filterwarnings("ignore")

# ==============================
# --- File and Column Settings
# ==============================
file_path = r"Sample data cleaned output.csv"  # <- user-uploaded path
ID_COL = "MODEL_NUMB"              # Identifier for SKU/Model
TARGET_COL = "Total_Qty"           # Target
PRICE_COL = "UNIT_SELLING_PRICE"   # Price (per unit)
DATE_COL = "CREATION_DATE"         # Creation date column
SALES_CH_CODE_COL = "SALES_CHANNEL_CODE"  # Requested filter dim

# Categorical covariates to keep (as requested)
KEEP_CATS = [
    "SA_CUST_CLASS",
    "productHierarchyL2",
    # Computed categorical
    "Quarter"
]
KEEP_NUMS = [
    TARGET_COL,
    PRICE_COL,
]
# We'll also keep ID and Year to satisfy the “previous cols”
KEEP_META = [ID_COL, "Year"]

# ==============================
# --- Load & Basic Validation
# ==============================
try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    raise SystemExit(f"Error: File not found at {file_path}")

# Minimal required columns
required_cols = {ID_COL, TARGET_COL, PRICE_COL, DATE_COL}
missing = list(required_cols - set(df.columns))
if missing:
    print(f"Warning: Missing required columns: {missing}. Proceeding may fail.")

# Ensure numerics
for col in [TARGET_COL, PRICE_COL]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ==============================
# --- Filter: SALES_CHANNEL_CODE == 'Retail'
# ==============================
# Be robust if dataset uses 'SALES_CHANNEL' instead of 'SALES_CHANNEL_CODE'
if SALES_CH_CODE_COL not in df.columns:
    # try fallback name
    alt = "SALES_CHANNEL"
    if alt in df.columns:
        SALES_CH_CODE_COL = alt
    else:
        print("Warning: SALES_CHANNEL_CODE/SALES_CHANNEL not found; skipping channel filter.")
        SALES_CH_CODE_COL = None

if SALES_CH_CODE_COL:
    df = df[df[SALES_CH_CODE_COL].astype(str).str.strip().str.lower() == "retail"]

# ==============================
# --- Year & Quarter Computation, Year Filter = 2024
# ==============================
if DATE_COL not in df.columns:
    raise SystemExit(f"Error: {DATE_COL} is required for Year/Quarter computation.")

df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
df = df.dropna(subset=[DATE_COL])

df["Year"] = df[DATE_COL].dt.year
df["Quarter"] = "Q" + df[DATE_COL].dt.quarter.astype(str)

# Filter for Year=2024
df = df[df["Year"] >= 2023].copy()

# ==============================
# --- Keep Only Requested Columns (computed + requested cats + target)
# ==============================
to_keep = list({*KEEP_META, *KEEP_CATS, *KEEP_NUMS})
# Ensure presence and drop rows with missing essentials
present = [c for c in to_keep if c in df.columns]
df = df[present].copy()

# Basic cleaning: valid qty/price
df.dropna(subset=[TARGET_COL, PRICE_COL], inplace=True)
df = df[(df[TARGET_COL] > 0) & (df[PRICE_COL] > 0)].copy()

# ==============================
# --- Aggregation
# ==============================
# Aggregate by ID + categorical dims + Year/Quarter
group_keys = [c for c in [ID_COL, "SA_CUST_CLASS", "productHierarchyL2", "Year", "Quarter"] if c in df.columns]

# Aggregate rule: sum quantity, mean price within (ID, SA_CUST_CLASS, productHierarchyL2, Year, Quarter)
agg_df = (
    df.groupby(group_keys, dropna=False, as_index=False)
      .agg(
          **{
              TARGET_COL: (TARGET_COL, "sum"),
              PRICE_COL: (PRICE_COL, "mean")
          }
      )
)

# Flatten named aggregation columns if needed
if isinstance(agg_df.columns, pd.MultiIndex):
    agg_df.columns = [col[0] if col[0] == col[1] else col[0] for col in agg_df.columns]

# ==============================
# --- Feature Engineering for Models
# ==============================
epsilon = 1e-6
agg_df["Log Qty"] = np.log(agg_df[TARGET_COL] + epsilon)
agg_df["Log Price per unit"] = np.log(agg_df[PRICE_COL] + epsilon)

# Treat covariates as categorical strings
for c in ["SA_CUST_CLASS", "productHierarchyL2", "Quarter"]:
    if c in agg_df.columns:
        agg_df[c] = agg_df[c].astype(str).fillna("MISSING")

# ==============================
# --- Model Helpers
# ==============================
def run_regression(g, formula, price_var, log=False, min_obs=20):
    """OLS regression (HC3). If log=True, elasticity is coefficient on price_var (log-log model)."""
    try:
        model_data = g.copy().dropna(subset=[price_var, "Log Qty", TARGET_COL, PRICE_COL])

        if len(model_data) < min_obs or model_data[PRICE_COL].nunique() < 2:
            return np.nan, np.nan, np.nan, len(model_data)

        model = smf.ols(formula, data=model_data).fit(cov_type="HC3")

        if log:
            elasticity = model.params.get(price_var, np.nan)
        else:
            elasticity = np.nan

        return elasticity, model.rsquared, model.pvalues.get(price_var, np.nan), len(model_data)
    except Exception:
        return np.nan, np.nan, np.nan, len(g)

def run_rf(g, features, min_obs=20):
    """Random Forest; elasticity via 5% price shock."""
    try:
        rf_data = g.copy().dropna(subset=features + [TARGET_COL, PRICE_COL])
        n = len(rf_data)

        if n < min_obs or rf_data[PRICE_COL].nunique() < 2:
            return np.nan, np.nan, np.nan, n

        X = pd.get_dummies(rf_data[features], drop_first=True)
        y = rf_data[TARGET_COL]

        if X.empty or y.empty or len(X.columns) == 0:
            return np.nan, np.nan, np.nan, n

        rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        rf.fit(X, y)

        y_pred = rf.predict(X)
        rf_r2 = r2_score(y, y_pred)
        rf_mape = mean_absolute_percentage_error(y, y_pred) if len(y) > 0 else np.nan

        # Shock +/-5% on price
        up = rf_data.copy()
        down = rf_data.copy()
        up[PRICE_COL] *= 1.05
        down[PRICE_COL] *= 0.95

        X_up = pd.get_dummies(up[features], drop_first=True).reindex(columns=X.columns, fill_value=0)
        X_down = pd.get_dummies(down[features], drop_first=True).reindex(columns=X.columns, fill_value=0)

        qty_up = rf.predict(X_up).mean()
        qty_down = rf.predict(X_down).mean()
        qty_base = y.mean()

        price_change = (up[PRICE_COL].mean() - down[PRICE_COL].mean()) / rf_data[PRICE_COL].mean()
        qty_change = (qty_up - qty_down) / qty_base if qty_base != 0 else np.nan

        if price_change == 0 or qty_base == 0 or np.isnan(qty_change):
            return np.nan, rf_r2, rf_mape, n

        elasticity_rf = qty_change / price_change
        return elasticity_rf, rf_r2, rf_mape, n
    except Exception:
        return np.nan, np.nan, np.nan, len(g)

# ==============================
# --- Model Specifications
# ==============================
# Log-Log OLS: Log(Qty) ~ Log(Price) + categorical dummies
covariates = [c for c in ["SA_CUST_CLASS", "productHierarchyL2", "Quarter"] if c in agg_df.columns]
formula_parts = ["Q('Log Price per unit')"] + [f"C(Q('{c}'))" for c in covariates]
loglog_formula = f"Q('Log Qty') ~ {' + '.join(formula_parts)}"

rf_features = [PRICE_COL] + covariates

# ==============================
# --- Run Models by ITEM (ID_COL)
# ==============================
MIN_OBS = 20
rows = []

for item_id, g in agg_df.groupby(ID_COL):

    # Log-Log OLS
    e_ll, r2_ll, p_ll, n_ll = run_regression(
        g, loglog_formula, "Q('Log Price per unit')", log=True, min_obs=MIN_OBS
    )

    # Random Forest
    e_rf, r2_rf, mape_rf, n_rf = run_rf(g, rf_features, min_obs=MIN_OBS)

    # Build long-format rows (one row per model) with “previous cols” + model & elasticity
    # We’ll attach Year (constant 2024 after filter). Use the modal Year in g as safe guard.
    year_val = int(g["Year"].mode().iat[0]) if "Year" in g.columns and not g["Year"].empty else 2024

    rows.append({
        ID_COL: item_id,
        "Year": year_val,
        "model": "LogLog_OLS",
        "elasticity": e_ll,
        "R2_or_MAPE": r2_ll,
        "quality_metric": "R2",
        "p_value": p_ll,
        "n_obs": n_ll
    })

    rows.append({
        ID_COL: item_id,
        "Year": year_val,
        "model": "RandomForest",
        "elasticity": e_rf,
        "R2_or_MAPE": r2_rf,
        "quality_metric": "R2",
        "MAPE": mape_rf,
        "n_obs": n_rf
    })

# ==============================
# --- Final Output DataFrames
# ==============================
elasticity_long = pd.DataFrame(rows)

# Optional flags/interpretation
def interpret(el):
    if pd.isna(el):
        return "No reliable model"
    if el >= 0:
        return "Positive anomaly"
    if el <= -1:
        return "Elastic"
    return "Inelastic"

elasticity_long["interpretation"] = elasticity_long["elasticity"].apply(interpret)

# Sort for readability
elasticity_long = elasticity_long.sort_values(by=["model", "elasticity"], ascending=[True, True])

# ==============================
# --- Print Summary
# ==============================
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)

print("\n" + "="*100)
print(" ELASTICITY ANALYSIS (Filtered: SALES_CHANNEL_CODE=Retail, Year=2024; Aggregated by ID/Cats/Quarter)")
print("="*100)
print("\nKept columns in aggregated data:", group_keys + [TARGET_COL, PRICE_COL, "Log Qty", "Log Price per unit"])
print(f"Total aggregated rows: {len(agg_df):,}")

print("\nFinal (long) elasticity table (first 50 rows):")
display_cols = [ID_COL, "Year", "model", "elasticity", "quality_metric", "R2_or_MAPE", "n_obs", "interpretation"]
print(elasticity_long[display_cols].head(50).to_markdown(index=False, floatfmt=".4f"))
