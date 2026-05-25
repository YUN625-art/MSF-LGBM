"""
增补实验B1：RF-78基线
使用78维原始特征展平（不做统计量扩展），RF分类
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import glob, os, time, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("增补实验B1：RF-78基线")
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

    # 先采样（避免内存问题）
    if sample_size and len(df) > sample_size:
        idx = np.random.choice(len(df), sample_size, replace=False)
        df = df.iloc[idx].reset_index(drop=True)

    y = df[label_col.strip()].apply(label_binary).values

    numeric_cols = []
    exclude = {label_col, 'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
               'Source IP', 'Destination IP', 'SimillarHTTP',
               'Fwd Header Length', 'Bwd Header Length',
               'Destination Port', 'Source Port'}
    for col in df.columns:
        if col in exclude:
            continue
        c = pd.to_numeric(df[col], errors='coerce')
        if c.notna().sum() / len(df) > 0.8:
            numeric_cols.append(col)

    X = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, col in enumerate(numeric_cols):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y, len(numeric_cols)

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
    return X, y, len(numeric_cols)

def build_window_flat(X, y, window_size=30):
    """直接将窗口内原始特征展平，不做统计量扩展"""
    n_features = X.shape[1]
    n_windows = len(X) // window_size
    Xw, yw = [], []
    for start in range(0, n_windows * window_size, window_size):
        win_X = X[start:start+window_size]
        win_y = y[start:start+window_size]
        Xw.append(win_X.flatten())  # 展平为 (window_size * n_features) 维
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
        X, y, n_feat = load_fn(path, sample)
    else:
        X, y, n_feat = load_fn(path, label, sample)

    Xw, yw = build_window_flat(X, y)
    print(f"  窗口数: {len(yw)}, 特征维度: {Xw.shape[1]} (= {n_feat} x 30)")

    X_tr, X_t, y_tr, y_t = train_test_split(Xw, yw, test_size=0.2, random_state=SEED, stratify=yw)
    X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)

    rf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=SEED, n_jobs=-1)
    start = time.time()
    rf.fit(X_tr, y_tr)
    t = time.time() - start
    preds = rf.predict(X_te)
    f1 = f1_score(y_te, preds)
    results[name] = (Xw.shape[1], f1, t)
    print(f"  >>> RF-78 F1: {f1:.4f}, 耗时: {t:.1f}s")

print("\n" + "=" * 60)
print("RF-78 结果汇总")
print("=" * 60)
for name, (dim, f1, t) in results.items():
    print(f"{name:<25} 维度={dim:<6} F1={f1:.4f}  耗时={t:.1f}s")
print("\n实验B1完成。")