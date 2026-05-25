"""
补充实验C2：目标域微调
CIC-IDS2017 → CSE-CIC-IDS2018，用不同比例目标域数据微调
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import glob, os, time, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("补充实验C2：目标域微调")
print("=" * 60)

SEED = 42
np.random.seed(SEED)
WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
IDS2017_PATH = "data/CICIDS2017/"
IDS2018_PATH = "data/CICIDS2018/"

# ==================== 列名映射表 ====================
COLUMN_MAPPING_2018_TO_2017 = {
    'Tot Fwd Pkts': 'Total Fwd Packets',
    'Tot Bwd Pkts': 'Total Backward Packets',
    'TotLen Fwd Pkts': 'Total Length of Fwd Packets',
    'TotLen Bwd Pkts': 'Total Length of Bwd Packets',
    'Fwd Pkt Len Max': 'Fwd Packet Length Max',
    'Fwd Pkt Len Min': 'Fwd Packet Length Min',
    'Fwd Pkt Len Mean': 'Fwd Packet Length Mean',
    'Fwd Pkt Len Std': 'Fwd Packet Length Std',
    'Bwd Pkt Len Max': 'Bwd Packet Length Max',
    'Bwd Pkt Len Min': 'Bwd Packet Length Min',
    'Bwd Pkt Len Mean': 'Bwd Packet Length Mean',
    'Bwd Pkt Len Std': 'Bwd Packet Length Std',
    'Flow Byts/s': 'Flow Bytes/s',
    'Flow Pkts/s': 'Flow Packets/s',
    'Fwd IAT Tot': 'Fwd IAT Total',
    'Bwd IAT Tot': 'Bwd IAT Total',
    'Pkt Len Min': 'Min Packet Length',
    'Pkt Len Max': 'Max Packet Length',
    'Pkt Len Mean': 'Packet Length Mean',
    'Pkt Len Std': 'Packet Length Variance',
}

def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

def get_numeric_columns(path, label_col):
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
    exclude = {label_col, 'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
               'Source IP', 'Destination IP', 'SimillarHTTP',
               'Fwd Header Length', 'Bwd Header Length'}
    numeric_cols = []
    for col in df.columns:
        if col in exclude:
            continue
        c = pd.to_numeric(df[col], errors='coerce')
        if c.notna().sum() / len(df) > 0.8:
            numeric_cols.append(col)
    return set(numeric_cols)

def load_and_align(path, label_col, id2017_col_names, sample_size=None):
    """加载数据并按IDS2017列名对齐"""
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
    current_cols = set(df.columns)

    matched_17, matched_cur = [], []
    for col_2017 in id2017_col_names:
        if col_2017 in current_cols:
            matched_17.append(col_2017)
            matched_cur.append(col_2017)
        else:
            for cur, mapped in COLUMN_MAPPING_2018_TO_2017.items():
                if mapped == col_2017 and cur in current_cols:
                    matched_17.append(col_2017)
                    matched_cur.append(cur)
                    break

    X = np.zeros((len(df), len(matched_cur)), dtype=np.float32)
    for i, col in enumerate(matched_cur):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y, matched_17

def compute_full_features(X, y, window_size=30):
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
                    col = win_X[:, j]; m, s = np.mean(col), np.std(col)
                    skew[j] = np.mean(((col - m) / (s + 1e-9)) ** 3) if s > 1e-9 else 0.0
                feat_list.append(skew)
            elif stat == 'kurt':
                kurt = np.zeros(n_features)
                for j in range(n_features):
                    col = win_X[:, j]; m, s = np.mean(col), np.std(col)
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


# ==================== 主程序 ====================
# 获取公共特征列
cols_17 = list(get_numeric_columns(IDS2017_PATH, ' Label'))
cols_18 = list(get_numeric_columns(IDS2018_PATH, 'Label'))

# 加载源域（CIC-IDS2017）
print("\n加载 CIC-IDS2017（源域）...")
X_17, y_17, _ = load_and_align(IDS2017_PATH, ' Label', cols_17)
Xw_17, yw_17 = compute_full_features(X_17, y_17)
print(f"  源域窗口: {Xw_17.shape}")

# 加载目标域（CSE-CIC-IDS2018），使用映射表对齐到IDS2017的特征空间
print("\n加载 CSE-CIC-IDS2018（目标域）...")
X_18, y_18, matched_18 = load_and_align(IDS2018_PATH, 'Label', cols_17, sample_size=None)
n_matched = len(matched_18)  # 公共原始特征数
print(f"  公共原始特征数: {n_matched}")
n_feat_18 = n_matched * 12   # 公共统计特征维度

# 找出公共特征在cols_17中的索引，用于从源域Xw_17中提取对应列
matched_idx_in_17 = [cols_17.index(c) for c in matched_18]

# 取前200万条作为目标域数据（若太大则采样）
if len(y_18) > 2000000:
    idx = np.random.choice(len(y_18), 2000000, replace=False)
    X_18 = X_18[idx]
    y_18 = y_18[idx]

Xw_18, yw_18 = compute_full_features(X_18, y_18)

# 划分目标域为微调候选池和测试集
X_tr18, X_te18, y_tr18, y_te18 = train_test_split(
    Xw_18, yw_18, test_size=0.3, random_state=SEED, stratify=yw_18
)
print(f"  目标域窗口: {Xw_18.shape}，公共统计特征维度: {n_feat_18}")
print(f"  微调候选池: {len(y_tr18)}, 测试集: {len(y_te18)}")

# 从源域912维特征中提取公共特征（按原始特征索引映射）
# 76原始特征 × 12统计量 = 912，特征排列：feature[j]的12个统计量在indices[j*12:(j+1)*12]
mask = []
for f in matched_idx_in_17:
    mask.extend(range(f*12, (f+1)*12))
Xw_17_common = Xw_17[:, mask]
print(f"  源域公共特征维度: {Xw_17_common.shape[1]}")

# 测试不同微调比例
ratios = [0.0, 0.01, 0.05, 0.1, 0.2]
results = []

for ratio in ratios:
    print(f"\n{'='*40}")
    if ratio == 0.0:
        # 零样本：用源域公共特征训练
        print(f"零样本迁移（无微调）")
        model = lgb.LGBMClassifier(
            n_estimators=200, max_depth=10, learning_rate=0.05,
            random_state=SEED, n_jobs=-1, verbose=-1
        )
        model.fit(Xw_17_common, yw_17)
    else:
        # 从微调候选池中按比例采样
        n_finetune = int(len(y_tr18) * ratio)
        if n_finetune < 100:
            n_finetune = 100
        idx = np.random.choice(len(y_tr18), n_finetune, replace=False)
        X_ft, y_ft = X_tr18[idx], y_tr18[idx]
        print(f"微调比例: {ratio*100:.0f}% ({len(y_ft)}条窗口)")

        model = lgb.LGBMClassifier(
            n_estimators=200, max_depth=10, learning_rate=0.05,
            random_state=SEED, n_jobs=-1, verbose=-1
        )
        model.fit(X_ft, y_ft)

    preds = model.predict(X_te18)
    f1 = f1_score(y_te18, preds)
    results.append((ratio, f1))
    print(f"  >>> F1: {f1:.4f}")

print("\n" + "=" * 60)
print("目标域微调结果汇总")
print("=" * 60)
print(f"{'微调比例':<12} {'F1':<10}")
print("-" * 22)
for ratio, f1 in results:
    label = "零样本" if ratio == 0.0 else f"{int(ratio*100)}%"
    print(f"{label:<12} {f1:<10.4f}")

print("\n实验C2完成。")