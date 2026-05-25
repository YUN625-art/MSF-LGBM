"""
增补实验B2：XGBoost基线
使用与MSF-LGBM完全相同的912维窗口特征，XGBoost分类
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import glob, os, time, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("增补实验B2：XGBoost基线")
print("=" * 60)

SEED = 42
np.random.seed(SEED)
WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1

IDS2017_PATH = "data/CICIDS2017/"
IDS2018_PATH = "data/CICIDS2018/"
UNSW_PATH = "data/NUSW-NB15/"

def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

def load_cic_csv(path, label_col, sample_size=None):
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    df_list = []
    for f in files:
        try:
            df_list.append(pd.read_csv(f, low_memory=False, encoding='utf-8'))
        except:
            try:
                df_list.append(pd.read_csv(f, low_memory=False, encoding='latin-1'))
            except:
                pass
    df = pd.concat(df_list, ignore_index=True)
    df.columns = [col.strip() for col in df.columns]

    if sample_size and len(df) > sample_size:
        idx = np.random.choice(len(df), sample_size, replace=False)
        df = df.iloc[idx].reset_index(drop=True)

    y = df[label_col.strip()].apply(label_binary).values
    numeric_cols = []
    exclude = {label_col, 'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
               'Source IP', 'Destination IP', 'SimillarHTTP',
               'Fwd Header Length', 'Bwd Header Length'}
    for col in df.columns:
        if col in exclude:
            continue
        c = pd.to_numeric(df[col], errors='coerce')
        if c.notna().sum() / len(df) > 0.8:
            numeric_cols.append(col)
    X = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, col in enumerate(numeric_cols):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), y

def load_unsw_csv(path, sample_size=500000):
    dfs = [pd.read_csv(os.path.join(path, f"UNSW-NB15_{i}.csv"), header=None) for i in range(1,5)]
    df = pd.concat(dfs, ignore_index=True)
    y = df.iloc[:,-1].apply(lambda x: 1 if int(x)==1 else 0).values
    numeric_cols = []
    for i in range(df.shape[1]-2):
        try:
            pd.to_numeric(df.iloc[:,i], errors='raise')
            numeric_cols.append(i)
        except:
            pass
    X = df.iloc[:, numeric_cols].fillna(0).values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if sample_size and len(X) > sample_size:
        idx = np.random.choice(len(X), sample_size, replace=False)
        X, y = X[idx], y[idx]
    return X, y

def compute_full_features(X, y, window_size=30):
    """完整12种统计量特征构建（与MSF-LGBM完全一致）"""
    stat_types = ['mean', 'std', 'max', 'min', 'p25', 'p50', 'p75',
                  'skew', 'kurt', 'range', 'cv', 'std']
    n_features = X.shape[1]
    n_windows = len(X) // window_size
    Xw, yw = [], []
    for start in range(0, n_windows * window_size, window_size):
        win_X = X[start:start+window_size]
        win_y = y[start:start+window_size]
        feat_list = []
        for stat in stat_types:
            if stat == 'mean':
                feat_list.append(np.mean(win_X, axis=0))
            elif stat == 'std':
                feat_list.append(np.std(win_X, axis=0))
            elif stat == 'max':
                feat_list.append(np.max(win_X, axis=0))
            elif stat == 'min':
                feat_list.append(np.min(win_X, axis=0))
            elif stat == 'p25':
                feat_list.append(np.percentile(win_X, 25, axis=0))
            elif stat == 'p50':
                feat_list.append(np.percentile(win_X, 50, axis=0))
            elif stat == 'p75':
                feat_list.append(np.percentile(win_X, 75, axis=0))
            elif stat == 'skew':
                skew = np.zeros(n_features)
                for j in range(n_features):
                    col = win_X[:, j]
                    m, s = np.mean(col), np.std(col)
                    skew[j] = np.mean(((col - m) / (s + 1e-9)) ** 3) if s > 1e-9 else 0.0
                feat_list.append(skew)
            elif stat == 'kurt':
                kurt = np.zeros(n_features)
                for j in range(n_features):
                    col = win_X[:, j]
                    m, s = np.mean(col), np.std(col)
                    kurt[j] = np.mean(((col - m) / (s + 1e-9)) ** 4) - 3 if s > 1e-9 else 0.0
                feat_list.append(kurt)
            elif stat == 'range':
                feat_list.append(np.max(win_X, axis=0) - np.min(win_X, axis=0))
            elif stat == 'cv':
                feat_list.append(np.std(win_X, axis=0) / (np.mean(win_X, axis=0) + 1e-9))
        Xw.append(np.concatenate(feat_list))
        r = win_y.sum() / len(win_y)
        yw.append(1 if r >= MALICIOUS_THRESH else 0)
    return np.array(Xw, dtype=np.float32), np.array(yw)

# 主程序
results = {}

for name, path, label, load_fn, sample in [
    ("CIC-IDS2017", IDS2017_PATH, ' Label', load_cic_csv, None),
    ("CSE-CIC-IDS2018", IDS2018_PATH, 'Label', load_cic_csv, 2000000),
    ("UNSW-NB15", UNSW_PATH, None, load_unsw_csv, 500000)
]:
    print(f"\n--- {name} ---")
    if name == "UNSW-NB15":
        X, y = load_fn(path, sample)
    else:
        X, y = load_fn(path, label, sample)

    Xw, yw = compute_full_features(X, y)
    print(f"  窗口数: {len(yw)}, 特征维度: {Xw.shape[1]}")

    X_tr, X_t, y_tr, y_t = train_test_split(Xw, yw, test_size=0.2, random_state=SEED, stratify=yw)
    X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)

    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=10, learning_rate=0.05,
        random_state=SEED, n_jobs=-1, verbosity=0
    )

    start = time.time()
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    t = time.time() - start
    preds = xgb_model.predict(X_te)
    f1 = f1_score(y_te, preds)
    results[name] = (Xw.shape[1], f1, t)
    print(f"  >>> XGBoost F1: {f1:.4f}, 耗时: {t:.1f}s")

print("\n" + "=" * 60)
print("XGBoost 结果汇总")
print("=" * 60)
print(f"{'数据集':<25} {'维度':<8} {'F1':<10} {'耗时':<10}")
for name, (dim, f1, t) in results.items():
    print(f"{name:<25} {dim:<8} {f1:<10.4f} {t:<10.1f}s")

print("\n对比：")
print(f"  MSF-LGBM (LightGBM) vs XGBoost (相同特征)")
print(f"{'数据集':<25} {'LightGBM':<10} {'XGBoost':<10} {'差值':<10}")
lgb_f1 = {"CIC-IDS2017": 0.9730, "CSE-CIC-IDS2018": 0.9600, "UNSW-NB15": 0.9628}
for name, (dim, f1, t) in results.items():
    diff = lgb_f1[name] - f1
    print(f"{name:<25} {lgb_f1[name]:<10.4f} {f1:<10.4f} {diff:+.4f}")

print("\n实验B2完成。")