"""
概念漂移验证 —— MSF-LGBM vs TSFresh
前80%窗口训练，后20%窗口测试（留一未来时段验证）
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import skew
from sklearn.metrics import f1_score
import glob, warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
TAU = 0.3
WINDOW_SIZE = 30
MAL_THRESH = 0.1

# ==================== 数据加载 ====================
print("Loading data...")
files = sorted(glob.glob('data/CICIDS2017/*.csv'))
df_list = []
for f in files:
    for enc in ['utf-8', 'latin-1']:
        try:
            df_list.append(pd.read_csv(f, low_memory=False, encoding=enc))
            break
        except:
            continue
df = pd.concat(df_list, ignore_index=True)
df.columns = [c.strip() for c in df.columns]

def label_binary(s):
    return 0 if 'BENIGN' in str(s).strip().upper() else 1
y = df['Label'].apply(label_binary).values

exclude = {'Flow ID', 'Src IP', 'Dst IP', 'Timestamp', 'Source IP', 'Destination IP',
           'SimillarHTTP', 'Fwd Header Length', 'Bwd Header Length', 'Label'}
num_cols = [col for col in df.columns if col not in exclude and
            pd.to_numeric(df[col], errors='coerce').notna().sum() / len(df) > 0.8]
X = np.zeros((len(df), len(num_cols)), dtype=np.float32)
for i, col in enumerate(num_cols):
    X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# 窗口化
n = len(X)
n_windows = n // WINDOW_SIZE
X_crop = X[:n_windows * WINDOW_SIZE]
y_crop = y[:n_windows * WINDOW_SIZE]
X_win = X_crop.reshape(n_windows, WINDOW_SIZE, -1)
y_win = np.array([1 if y_crop[i * WINDOW_SIZE:(i + 1) * WINDOW_SIZE].sum() / WINDOW_SIZE >= MAL_THRESH else 0
                  for i in range(n_windows)])
print(f"Total windows: {len(y_win)}, mal={y_win.mean():.3f}")

# 偏度掩码（全局计算）
skew_abs = np.array([np.abs(skew(X_win[:, :, d].flatten())) for d in range(X_win.shape[-1])])
high_skew = skew_abs >= TAU
print(f"High skew dims: {high_skew.sum()}/{len(high_skew)}")

def build_msf(X_w):
    """构建MSF特征"""
    n, N, D = X_w.shape
    m = np.mean(X_w, axis=1)
    s = np.std(X_w, axis=1, ddof=1)
    mx = np.max(X_w, axis=1)
    mn = np.min(X_w, axis=1)
    p25 = np.percentile(X_w, 25, axis=1)
    p50 = np.percentile(X_w, 50, axis=1)
    p75 = np.percentile(X_w, 75, axis=1)
    rng = mx - mn
    cv = s / (np.abs(m) + 1e-9)
    f = [m, s, mx, mn, p25, p50, p75, rng, cv]
    if high_skew.any():
        Xh = X_w[:, :, high_skew]
        mh = m[:, high_skew]
        sh = s[:, high_skew] + 1e-9
        z = (Xh - mh[:, None, :]) / sh[:, None, :]
        f.append(np.mean(z ** 3, axis=1))
        f.append(np.mean(z ** 4, axis=1) - 3)
    return np.concatenate(f, axis=1).astype(np.float32)

def build_tsfresh(X):
    """构建TSFresh特征"""
    from tsfresh import extract_features
    from tsfresh.feature_extraction import MinimalFCParameters
    n, seq, d = X.shape
    df_f = pd.DataFrame(X.reshape(-1, d), columns=[f'f{i}' for i in range(d)])
    df_f['id'] = np.repeat(np.arange(n), seq)
    df_f['time'] = np.tile(np.arange(seq), n)
    feat = extract_features(df_f, column_id='id', column_sort='time',
                           default_fc_parameters=MinimalFCParameters(),
                           disable_progressbar=True, n_jobs=1)
    return feat.fillna(0).values.astype(np.float32)

# ==================== 留一未来时段验证 ====================
# 前80%窗口训练，后20%窗口测试
split_idx = int(len(y_win) * 0.8)
tr_idx = slice(0, split_idx)
te_idx = slice(split_idx, len(y_win))
y_tr, y_te = y_win[tr_idx], y_win[te_idx]

print(f"\nTrain: {len(y_tr)} windows, mal={y_tr.mean():.3f}")
print(f"Test:  {len(y_te)} windows, mal={y_te.mean():.3f}")

# 构建特征
print("\nBuilding MSF features...")
X_tr_msf = build_msf(X_win[tr_idx])
X_te_msf = build_msf(X_win[te_idx])
print(f"MSF dim: {X_tr_msf.shape[1]}")

print("Building TSFresh features (training set)...")
X_tr_tsf = build_tsfresh(X_win[tr_idx])
print(f"TSFresh dim (raw): {X_tr_tsf.shape[1]}")

print("Building TSFresh features (test set)...")
X_te_tsf = build_tsfresh(X_win[te_idx])

# TSFresh降维（在完整训练集上拟合）
if X_tr_tsf.shape[1] > 500:
    from sklearn.feature_selection import SelectKBest, f_classif
    sel = SelectKBest(f_classif, k=500).fit(X_tr_tsf, y_tr)
    X_tr_tsf = sel.transform(X_tr_tsf)
    X_te_tsf = sel.transform(X_te_tsf)
    print(f"TSFresh dim (after selection): {X_tr_tsf.shape[1]}")

# 训练与评估
print("\nTraining MSF-LGBM...")
m_msf = lgb.LGBMClassifier(n_estimators=200, max_depth=10, learning_rate=0.05, random_state=SEED, verbose=-1)
m_msf.fit(X_tr_msf, y_tr)
f1_msf = f1_score(y_te, m_msf.predict(X_te_msf))

print("Training TSFresh+LightGBM...")
m_tsf = lgb.LGBMClassifier(n_estimators=200, max_depth=10, learning_rate=0.05, random_state=SEED, verbose=-1)
m_tsf.fit(X_tr_tsf, y_tr)
f1_tsf = f1_score(y_te, m_tsf.predict(X_te_tsf))

print(f"\n===== Results =====")
print(f"MSF-LGBM F1: {f1_msf:.4f}")
print(f"TSFresh F1:  {f1_tsf:.4f}")
print(f"MSF-LGBM leads by: {f1_msf - f1_tsf:.4f}")

# 同分布参考
print(f"\n===== Reference (same-distribution split) =====")
print(f"MSF-LGBM (same-dist): ~0.9730")
print(f"TSFresh (same-dist): ~0.9311")