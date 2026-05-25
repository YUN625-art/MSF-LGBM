"""
实验一（窗口分层版）：展平序列 + 随机森林基线
三个数据集统一使用窗口级分层随机划分
输入：窗口内30条流 × 6维 展平为 180维向量
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import time, glob, os, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("实验一（窗口分层版）：展平序列 + 随机森林基线")
print("统一策略：窗口级分层随机划分 8:1:1")
print("=" * 60)

IDS2017_PATH = "data/CICIDS2017/"
IDS2018_PATH = "data/CICIDS2018/"
UNSW_PATH   = "data/NUSW-NB15/"

WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
SEED = 42
np.random.seed(SEED)

def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

def find_col(df, keywords):
    for c in df.columns:
        if all(k.lower() in c.lower().strip() for k in keywords):
            return c
    return None

def extract_basic_features(df):
    n = len(df)
    pc = find_col(df, ['protocol'])
    proto = pd.to_numeric(df[pc], errors='coerce').fillna(0).values if pc else np.full(n, 6)
    fc = find_col(df, ['total','fwd','packets'])
    bc = find_col(df, ['total','backward','packets'])
    pkts = (pd.to_numeric(df[fc], errors='coerce').fillna(0).values +
            pd.to_numeric(df[bc], errors='coerce').fillna(0).values if fc and bc else np.zeros(n))
    fl = find_col(df, ['total','length','fwd'])
    bl = find_col(df, ['total','length','bwd'])
    bys = (pd.to_numeric(df[fl], errors='coerce').fillna(0).values +
           pd.to_numeric(df[bl], errors='coerce').fillna(0).values if fl and bl else np.zeros(n))
    dc = find_col(df, ['flow','duration'])
    dur = pd.to_numeric(df[dc], errors='coerce').fillna(0).values if dc else np.zeros(n)
    sc = find_col(df, ['source','port'])
    sp  = pd.to_numeric(df[sc], errors='coerce').fillna(0).values if sc else np.zeros(n)
    dpc = find_col(df, ['dest','port'])
    dp  = pd.to_numeric(df[dpc], errors='coerce').fillna(0).values if dpc else np.zeros(n)
    return np.column_stack([proto, pkts, bys, dur, sp, dp]).astype(np.float32)

def load_all_windows(path, label_col, sample_size=None):
    """加载所有文件，构建所有窗口，返回展平的X和y"""
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    Xw_all, yw_all = [], []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df['bl'] = df[label_col].apply(label_binary)
            Xb = extract_basic_features(df)
            for s in range(0, len(df)-WINDOW_SIZE+1, WINDOW_SIZE):
                Xw_all.append(Xb[s:s+WINDOW_SIZE].flatten())
                r = df['bl'].values[s:s+WINDOW_SIZE].sum()/WINDOW_SIZE
                yw_all.append(1 if r>=MALICIOUS_THRESH else 0)
        except:
            pass
    X = np.array(Xw_all, dtype=np.float32)
    y = np.array(yw_all)
    if sample_size and len(y)>sample_size:
        idx = np.random.choice(len(y), sample_size, replace=False)
        X, y = X[idx], y[idx]
    print(f"  总窗口: {len(y)}, 恶意: {y.sum()}")
    return X, y

def load_unsw_windows(path, sample_size=500000):
    dfs = [pd.read_csv(os.path.join(path, f"UNSW-NB15_{i}.csv"), header=None) for i in range(1,5)]
    df = pd.concat(dfs, ignore_index=True)
    y  = df.iloc[:,-1].apply(lambda x: 1 if int(x)==1 else 0).values
    Xb = np.column_stack([
        pd.to_numeric(df.iloc[:,1], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,21], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,21], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,15], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,2], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,4], errors='coerce').fillna(0).values
    ]).astype(np.float32)
    if sample_size and len(y)>sample_size:
        idx = np.random.choice(len(y), sample_size, replace=False)
        Xb, y = Xb[idx], y[idx]
    Xw, yw = [], []
    for s in range(0, len(y)-WINDOW_SIZE+1, WINDOW_SIZE):
        Xw.append(Xb[s:s+WINDOW_SIZE].flatten())
        r = y[s:s+WINDOW_SIZE].sum()/WINDOW_SIZE
        yw.append(1 if r>=MALICIOUS_THRESH else 0)
    print(f"  总窗口: {len(yw)}, 恶意: {sum(yw)}")
    return np.array(Xw, dtype=np.float32), np.array(yw)

# 加载
print("\n[1/3] CIC-IDS2017...")
X17, y17 = load_all_windows(IDS2017_PATH, ' Label')
print("[2/3] CSE-CIC-IDS2018...")
X18, y18 = load_all_windows(IDS2018_PATH, 'Label', sample_size=2000000)
print("[3/3] UNSW-NB15...")
Xun, yun = load_unsw_windows(UNSW_PATH)

# 窗口级分层划分 + 训练
datasets = {"CIC-IDS2017":(X17,y17),"CSE-CIC-IDS2018":(X18,y18),"UNSW-NB15":(Xun,yun)}
results = {}
for name,(X,y) in datasets.items():
    X_tr, X_t, y_tr, y_t = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=42, stratify=y_t)
    print(f"\n{name}: train={len(y_tr)} val={len(y_va)} test={len(y_te)}")
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    rf.fit(X_tr_s, y_tr)
    pr = rf.predict(sc.transform(X_te))
    f1 = f1_score(y_te, pr, average='binary')
    acc = accuracy_score(y_te, pr)
    prec = precision_score(y_te, pr, average='binary')
    rec = recall_score(y_te, pr, average='binary')
    results[name] = (f1, acc, prec, rec)
    print(f"  Test F1={f1:.4f}, Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}")

print("\n" + "="*60)
print("实验一（最终确定版）结果汇总")
print("="*60)
print(f"{'数据集':<22} {'F1':<8} {'Acc':<8} {'Prec':<8} {'Recall':<8}")
for n,(f1,ac,pr,re) in results.items():
    print(f"{n:<22} {f1:<8.4f} {ac:<8.4f} {pr:<8.4f} {re:<8.4f}")
print("\n这是最终使用的RF基线，所有后续实验均采用相同划分。")
print("实验一完成。")
