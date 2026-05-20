"""
Comprehensive GNN pipeline analysis script.
Steps 1-5: commit features, data analysis, leakage test, node features, normalization.
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
# This script lives inside graph_ready_sampling_v2/ at the repo root (the artifact dir).
V2_OUT   = Path(__file__).resolve().parent
BASE     = str(V2_OUT)
FEATURES = str(V2_OUT / "features")

# ============================================================
# STEP 1: Check commit-level feature outputs
# ============================================================
print("=" * 70)
print("STEP 1: COMMIT-LEVEL FEATURE OUTPUT CHECK")
print("=" * 70)

csv_files = [
    "final_commit_features_raw.csv",
    "final_commit_features_normalized.csv",
    "final_commit_features_normalized_final.csv",
]

for fname in csv_files:
    path = f"{FEATURES}/{fname}"
    print(f"\n--- {fname} ---")
    try:
        df = pd.read_csv(path)
        print(f"  Shape: {df.shape}")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        non_num_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        print(f"  Numeric cols ({len(num_cols)}): {num_cols[:8]}{'...' if len(num_cols)>8 else ''}")
        print(f"  Non-numeric cols ({len(non_num_cols)}): {non_num_cols}")
        nan_total = df.isnull().sum().sum()
        print(f"  Total NaN: {nan_total}")
        if num_cols:
            inf_total = np.isinf(df[num_cols].values).sum()
            print(f"  Total Inf: {inf_total}")
        if 'commit_type' in df.columns:
            print(f"  Label distribution (commit_type):")
            print(df['commit_type'].value_counts().to_string(indent=4))
        elif 'y_binary' in df.columns:
            print(f"  y_binary distribution: {dict(df['y_binary'].value_counts())}")
    except Exception as e:
        print(f"  ERROR: {e}")

print("\n--- normalization_report.txt ---")
try:
    with open(f"{FEATURES}/normalization_report.txt", "r") as f:
        print(f.read()[:3000])
except Exception as e:
    print(f"  ERROR: {e}")

# ============================================================
# STEP 2: Data analysis on normalized_final.csv
# ============================================================
print("\n" + "=" * 70)
print("STEP 2: DATA ANALYSIS — final_commit_features_normalized_final.csv")
print("=" * 70)

df_final = pd.read_csv(f"{FEATURES}/final_commit_features_normalized_final.csv")
id_cols = ['hash', 'repo_url', 'commit_datetime', 'commit_type', 'y_binary']
# also has_sdlc_data which is binary — keep as feature
feature_cols = [c for c in df_final.columns if c not in id_cols]
numeric_features = df_final[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
print(f"\nShape: {df_final.shape}")
print(f"Numeric features ({len(numeric_features)}): {numeric_features}")

print("\n--- Per-feature stats grouped by commit_type ---")
for ct in ['VCC', 'FC', 'normal']:
    sub = df_final[df_final['commit_type'] == ct][numeric_features]
    print(f"\n  commit_type = {ct}  (n={len(sub)})")
    stats_df = pd.DataFrame({
        'mean': sub.mean(),
        'std': sub.std(),
        'min': sub.min(),
        'max': sub.max(),
        'skew': sub.skew()
    })
    print(stats_df.to_string())

print("\n--- Top-10 Spearman correlation pairs ---")
corr_matrix = df_final[numeric_features].corr(method='spearman')
# Get upper triangle pairs
pairs = []
for i, c1 in enumerate(numeric_features):
    for j, c2 in enumerate(numeric_features):
        if j > i:
            pairs.append((abs(corr_matrix.loc[c1, c2]), c1, c2, corr_matrix.loc[c1, c2]))
pairs.sort(reverse=True)
for rho_abs, c1, c2, rho in pairs[:10]:
    print(f"  {c1:40s} <-> {c2:40s}  rho={rho:.4f}")

print("\n--- Per-feature distribution percentiles ---")
pct_df = df_final[numeric_features].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
pct_df = pct_df[['min', '5%', '25%', '50%', '75%', '95%', 'max']]
print(pct_df.to_string())

# ============================================================
# STEP 3: Leakage test on normalized_final.csv
# ============================================================
print("\n" + "=" * 70)
print("STEP 3: LEAKAGE TEST — VCC vs normal only")
print("=" * 70)

df_vcc_norm = df_final[df_final['commit_type'].isin(['VCC', 'normal'])].copy()
df_vcc_norm['y'] = (df_vcc_norm['commit_type'] == 'VCC').astype(int)
print(f"  VCC: {(df_vcc_norm['y']==1).sum()}, normal: {(df_vcc_norm['y']==0).sum()}")

print("\n--- Univariate AUC per feature ---")
aucs = []
for col in numeric_features:
    try:
        auc = roc_auc_score(df_vcc_norm['y'], df_vcc_norm[col])
        auc = max(auc, 1 - auc)  # flip if < 0.5
        aucs.append((auc, col))
    except Exception as e:
        aucs.append((np.nan, col))
aucs.sort(reverse=True)
leaky = []
for auc, col in aucs:
    flag = " *** LEAKY ***" if auc >= 0.65 else ""
    print(f"  {col:45s}  AUC={auc:.4f}{flag}")
    if auc >= 0.65:
        leaky.append(col)
print(f"\n  Leaky features (AUC>=0.65): {leaky}")

print("\n--- Random Forest: VCC vs normal, all features ---")
X_rf = df_vcc_norm[numeric_features].fillna(df_vcc_norm[numeric_features].median())
y_rf = df_vcc_norm['y']
rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42, n_jobs=-1)
cv_aucs = cross_val_score(rf, X_rf, y_rf, cv=5, scoring='roc_auc')
rf.fit(X_rf, y_rf)
train_auc = roc_auc_score(y_rf, rf.predict_proba(X_rf)[:, 1])
print(f"  Train AUC: {train_auc:.4f}")
print(f"  5-fold CV AUC: {cv_aucs.mean():.4f} +/- {cv_aucs.std():.4f}  (folds: {[round(a,4) for a in cv_aucs]})")
importances = sorted(zip(rf.feature_importances_, numeric_features), reverse=True)
print("  Top-10 feature importances:")
for imp, col in importances[:10]:
    print(f"    {col:45s}  {imp:.4f}")

# ============================================================
# STEP 4: Check node-level features
# ============================================================
print("\n" + "=" * 70)
print("STEP 4: NODE-LEVEL FEATURE CHECK")
print("=" * 70)

# --- function_info.csv ---
print("\n--- function_info.csv ---")
fn_num_cols = ['num_lines_of_code', 'complexity', 'token_count', 'parameters',
               'length', 'top_nesting_level', 'loc_before', 'complexity_before',
               'tokens_before', 'start_line', 'end_line']
fn_id_cols = ['hash', 'commit_label', 'name', 'filename']
fn_load_cols = fn_id_cols + fn_num_cols

# Check which columns actually exist
header_df = pd.read_csv(f"{BASE}/function_info.csv", nrows=0)
fn_avail_num = [c for c in fn_num_cols if c in header_df.columns]
fn_avail_id = [c for c in fn_id_cols if c in header_df.columns]
fn_load = [c for c in fn_load_cols if c in header_df.columns]
print(f"  Available numeric cols: {fn_avail_num}")
print(f"  Available id cols: {fn_avail_id}")

df_fn = pd.read_csv(f"{BASE}/function_info.csv", usecols=fn_load, low_memory=False)
print(f"  Shape: {df_fn.shape}")

fn_stats = []
for col in fn_avail_num:
    s = df_fn[col]
    nan_pct = s.isna().mean() * 100
    # convert to numeric if needed
    s_num = pd.to_numeric(s, errors='coerce')
    zero_pct = (s_num == 0).sum() / len(s_num) * 100
    sk = s_num.dropna().skew() if s_num.dropna().__len__() > 2 else np.nan
    fn_stats.append({
        'col': col,
        'mean': s_num.mean(),
        'std': s_num.std(),
        'min': s_num.min(),
        'max': s_num.max(),
        'skew': sk,
        '%_zeros': zero_pct,
        '%_nan': nan_pct
    })
    print(f"  {col:25s}  mean={s_num.mean():.2f}  std={s_num.std():.2f}  min={s_num.min():.1f}  max={s_num.max():.1f}  skew={sk:.2f}  %zero={zero_pct:.1f}  %nan={nan_pct:.1f}")

fn_needs_norm = [r['col'] for r in fn_stats if abs(r['skew']) > 1.5 or r['max'] > 100 or r['%_nan'] > 0]
print(f"\n  -> Needs normalization: {fn_needs_norm}")

# --- file_info.csv ---
print("\n--- file_info.csv ---")
fi_header = pd.read_csv(f"{BASE}/file_info.csv", nrows=0)
print(f"  All columns: {list(fi_header.columns)}")
fi_num_cols = [c for c in fi_header.columns if c not in ['hash', 'commit_label', 'filename', 'old_path', 'new_path', 'change_type']]
fi_id_cols = [c for c in ['hash', 'commit_label', 'filename'] if c in fi_header.columns]
fi_load = fi_id_cols + fi_num_cols
print(f"  Numeric cols to load: {fi_num_cols}")

df_fi = pd.read_csv(f"{BASE}/file_info.csv", usecols=fi_load, low_memory=False)
print(f"  Shape: {df_fi.shape}")

fi_stats = []
for col in fi_num_cols:
    s_num = pd.to_numeric(df_fi[col], errors='coerce')
    nan_pct = s_num.isna().mean() * 100
    zero_pct = (s_num == 0).sum() / len(s_num) * 100
    sk = s_num.dropna().skew() if len(s_num.dropna()) > 2 else np.nan
    fi_stats.append({
        'col': col,
        'mean': s_num.mean(),
        'std': s_num.std(),
        'min': s_num.min(),
        'max': s_num.max(),
        'skew': sk,
        '%_zeros': zero_pct,
        '%_nan': nan_pct
    })
    print(f"  {col:30s}  mean={s_num.mean():.2f}  std={s_num.std():.2f}  min={s_num.min():.1f}  max={s_num.max():.1f}  skew={sk:.2f}  %zero={zero_pct:.1f}  %nan={nan_pct:.1f}")

fi_needs_norm = [r['col'] for r in fi_stats if abs(r['skew']) > 1.5 or r['max'] > 100 or r['%_nan'] > 0]
print(f"\n  -> Needs normalization: {fi_needs_norm}")

# --- hunk_info.csv ---
print("\n--- hunk_info.csv ---")
hi_header = pd.read_csv(f"{BASE}/hunk_info.csv", nrows=0)
print(f"  All columns: {list(hi_header.columns)}")
hi_exclude = ['hash', 'commit_label', 'name', 'filename', 'signature', 'code', 'before_change',
              'function_change_type', 'extraction_method', 'node_type']
hi_num_cols = [c for c in hi_header.columns if c not in hi_exclude]
hi_id_cols = [c for c in ['hash', 'commit_label', 'name', 'filename'] if c in hi_header.columns]
hi_load = hi_id_cols + hi_num_cols
print(f"  Numeric cols to load: {hi_num_cols}")

df_hi = pd.read_csv(f"{BASE}/hunk_info.csv", usecols=hi_load, low_memory=False)
print(f"  Shape: {df_hi.shape}")

hi_stats = []
for col in hi_num_cols:
    s_num = pd.to_numeric(df_hi[col], errors='coerce')
    nan_pct = s_num.isna().mean() * 100
    zero_pct = (s_num == 0).sum() / len(s_num) * 100
    sk = s_num.dropna().skew() if len(s_num.dropna()) > 2 else np.nan
    hi_stats.append({
        'col': col,
        'mean': s_num.mean(),
        'std': s_num.std(),
        'min': s_num.min(),
        'max': s_num.max(),
        'skew': sk,
        '%_zeros': zero_pct,
        '%_nan': nan_pct
    })
    print(f"  {col:30s}  mean={s_num.mean():.2f}  std={s_num.std():.2f}  min={s_num.min():.1f}  max={s_num.max():.1f}  skew={sk:.2f}  %zero={zero_pct:.1f}  %nan={nan_pct:.1f}")

hi_needs_norm = [r['col'] for r in hi_stats if abs(r['skew']) > 1.5 or r['max'] > 100 or r['%_nan'] > 0]
print(f"\n  -> Needs normalization: {hi_needs_norm}")

# ============================================================
# STEP 5: Normalize node-level features
# ============================================================
print("\n" + "=" * 70)
print("STEP 5: NORMALIZE NODE-LEVEL FEATURES")
print("=" * 70)

def normalize_and_save(df, id_cols_list, num_cols_list, outpath, label):
    """Fill NaN, log1p skewed, StandardScaler, save."""
    df_out = df[id_cols_list].copy()
    df_num = df[num_cols_list].copy()

    # Convert to numeric
    for col in num_cols_list:
        df_num[col] = pd.to_numeric(df_num[col], errors='coerce')

    # Fill NaN with median
    medians = df_num.median()
    df_num = df_num.fillna(medians)

    # Log1p skewed (skew > 1.5) — only on non-negative features
    skewed_cols = []
    for col in num_cols_list:
        sk = df_num[col].skew()
        if abs(sk) > 1.5 and df_num[col].min() >= 0:
            df_num[col] = np.log1p(df_num[col])
            skewed_cols.append(col)
    print(f"  [{label}] Log1p-transformed ({len(skewed_cols)} cols): {skewed_cols}")

    # StandardScaler
    scaler = StandardScaler()
    df_num_scaled = pd.DataFrame(scaler.fit_transform(df_num),
                                  columns=num_cols_list, index=df_num.index)

    result = pd.concat([df_out.reset_index(drop=True), df_num_scaled.reset_index(drop=True)], axis=1)
    result.to_csv(outpath, index=False)
    print(f"  [{label}] Saved: {outpath}  shape={result.shape}")
    return result, num_cols_list

# --- function_info normalization ---
print("\n-- Normalizing function_info --")
fn_out_path = f"{FEATURES}/function_numeric_features_normalized.csv"
fn_id_save = [c for c in ['hash', 'name', 'filename'] if c in df_fn.columns]
df_fn_norm, fn_norm_cols = normalize_and_save(
    df_fn, fn_id_save, fn_avail_num, fn_out_path, "function")

# --- file_info normalization ---
print("\n-- Normalizing file_info --")
fi_out_path = f"{FEATURES}/file_numeric_features_normalized.csv"
fi_id_save = [c for c in ['hash', 'filename'] if c in df_fi.columns]
df_fi_norm, fi_norm_cols = normalize_and_save(
    df_fi, fi_id_save, fi_num_cols, fi_out_path, "file")

# --- hunk_info normalization ---
print("\n-- Normalizing hunk_info --")
hi_out_path = f"{FEATURES}/hunk_numeric_features_normalized.csv"
hi_id_save = [c for c in ['hash', 'name', 'filename'] if c in df_hi.columns]
df_hi_norm, hi_norm_cols = normalize_and_save(
    df_hi, hi_id_save, hi_num_cols, hi_out_path, "hunk")

# ============================================================
# STEP 5b: Leakage check on normalized node features
# ============================================================
print("\n" + "=" * 70)
print("STEP 5b: LEAKAGE CHECK ON NORMALIZED NODE FEATURES (VCC vs normal)")
print("=" * 70)

def node_leakage_check(df_orig, df_norm, norm_cols, label_col, node_label):
    """Univariate AUC leakage check for node-level normalized features."""
    # Merge label back
    if label_col not in df_norm.columns:
        df_check = df_norm.copy()
        df_check[label_col] = df_orig[label_col].values
    else:
        df_check = df_norm.copy()

    df_vn = df_check[df_check[label_col].isin(['VCC', 'normal', 0, 1])].copy()
    # Handle both string and int labels
    if df_vn[label_col].dtype == object:
        df_vn = df_vn[df_vn[label_col].isin(['VCC', 'normal'])]
        df_vn['y'] = (df_vn[label_col] == 'VCC').astype(int)
    else:
        df_vn = df_vn[df_vn[label_col].isin([0, 1])]
        df_vn['y'] = df_vn[label_col].astype(int)

    print(f"\n  [{node_label}] VCC: {(df_vn['y']==1).sum()}, normal: {(df_vn['y']==0).sum()}")
    aucs = []
    for col in norm_cols:
        if col not in df_vn.columns:
            continue
        try:
            auc = roc_auc_score(df_vn['y'], df_vn[col])
            auc = max(auc, 1 - auc)
            aucs.append((auc, col))
        except:
            aucs.append((np.nan, col))
    aucs.sort(reverse=True)
    leaky = []
    for auc, col in aucs:
        flag = " *** LEAKY ***" if (auc is not None and auc >= 0.65) else ""
        print(f"    {col:35s}  AUC={auc:.4f}{flag}")
        if auc is not None and auc >= 0.65:
            leaky.append(col)
    print(f"  [{node_label}] Leaky features: {leaky}")

# function_info leakage
df_fn_check = df_fn_norm.copy()
df_fn_check['commit_label'] = df_fn['commit_label'].values
node_leakage_check(df_fn, df_fn_check, fn_norm_cols, 'commit_label', 'function')

# file_info leakage
df_fi_check = df_fi_norm.copy()
df_fi_check['commit_label'] = df_fi['commit_label'].values
node_leakage_check(df_fi, df_fi_check, fi_norm_cols, 'commit_label', 'file')

# hunk_info leakage
df_hi_check = df_hi_norm.copy()
df_hi_check['commit_label'] = df_hi['commit_label'].values
node_leakage_check(df_hi, df_hi_check, hi_norm_cols, 'commit_label', 'hunk')

print("\n" + "=" * 70)
print("ALL DONE")
print("=" * 70)
