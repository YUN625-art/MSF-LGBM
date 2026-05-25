"""
增补实验B4（修正版2）：跨数据集泛化
修复列名映射 + 放宽有效率阈值
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score
import glob, os, time, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("增补实验B4（修正版2）：跨数据集泛化")
print("修复列名映射 + 放宽有效率阈值")
print("=" * 60)

SEED = 42
np.random.seed(SEED)
WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
IDS2017_PATH = "data/CICIDS2017/"
IDS2018_PATH = "data/CICIDS2018/"

# ==================== 列名映射表（CSE-CIC-IDS2018缩写 → CIC-IDS2017完整名） ====================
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

def get_numeric_columns(path, label_col, effective_ratio=0.5):
    """获取数值特征列名，放宽有效率阈值"""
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
        if c.notna().sum() / len(df) > effective_ratio:
            numeric_cols.append(col)
    return set(numeric_cols)

def align_features(path, label_col, id2017_col_names, sample_size=None):
    """
    加载数据集，将列名映射为IDS2017的命名标准，仅保留公共特征
    返回 X, y, 实际使用的IDS2017列名列表
    """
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

    # 将当前数据集的列名映射为IDS2017的命名标准
    current_cols = set(df.columns)

    # 找出两个数据集都能匹配上的公共特征
    matched_cols_2017 = []
    matched_cols_current = []

    for col_2017 in id2017_col_names:
        if col_2017 in current_cols:
            # 直接匹配
            matched_cols_2017.append(col_2017)
            matched_cols_current.append(col_2017)
        else:
            # 查找映射关系：当前数据集的某个列是否映射到了col_2017
            for curr_col, mapped in COLUMN_MAPPING_2018_TO_2017.items():
                if mapped == col_2017 and curr_col in current_cols:
                    matched_cols_2017.append(col_2017)
                    matched_cols_current.append(curr_col)
                    break

    # 提取特征
    X = np.zeros((len(df), len(matched_cols_current)), dtype=np.float32)
    for i, col in enumerate(matched_cols_current):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y, matched_cols_2017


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
# 获取两个数据集的数值特征列（放宽到50%有效率）
cols_17 = get_numeric_columns(IDS2017_PATH, ' Label', effective_ratio=0.5)
cols_18 = get_numeric_columns(IDS2018_PATH, 'Label', effective_ratio=0.5)
print(f"IDS2017数值特征: {len(cols_17)}, IDS2018数值特征: {len(cols_18)}")

# 加载并对齐（将IDS2018的列名映射为IDS2017标准）
print("\n加载 CIC-IDS2017 训练集...")
X_17_full, y_17, used_17 = align_features(IDS2017_PATH, ' Label', cols_17)
print(f"  对齐特征数: {len(used_17)}")

print("\n加载 CSE-CIC-IDS2018 测试集...")
X_18_full, y_18, used_18 = align_features(IDS2018_PATH, 'Label', cols_17, sample_size=2000000)
print(f"  对齐特征数: {len(used_18)}")

# 找出两个数据集共有的特征（按IDS2017的列名）
common_cols = sorted(set(used_17) & set(used_18))
print(f"  实际公共特征数: {len(common_cols)}")

# 找出公共特征在各自特征列表中的索引
idx_17 = [used_17.index(c) for c in common_cols]
idx_18 = [used_18.index(c) for c in common_cols]

# 提取只包含公共特征的数据
X_17 = X_17_full[:, idx_17]
X_18 = X_18_full[:, idx_18]
print(f"  IDS2017特征矩阵: {X_17.shape}, IDS2018特征矩阵: {X_18.shape}")

# 构建窗口特征
print("\n构建窗口特征...")
Xw_17, yw_17 = compute_full_features(X_17, y_17)
Xw_18, yw_18 = compute_full_features(X_18, y_18)
print(f"  IDS2017窗口: {Xw_17.shape}, IDS2018窗口: {Xw_18.shape}")

# 训练
print("\n在CIC-IDS2017上训练LightGBM...")
model = lgb.LGBMClassifier(
    n_estimators=200, max_depth=10, learning_rate=0.05,
    random_state=SEED, n_jobs=-1, verbose=-1
)
model.fit(Xw_17, yw_17)

# 预测
preds = model.predict(Xw_18)
f1 = f1_score(yw_18, preds)

print(f"\n{'='*60}")
print(f"跨数据集泛化结果（修正后）")
print(f"{'='*60}")
print(f"  公共特征数: {len(used_17)}")
print(f"  窗口特征维度: {Xw_17.shape[1]}")
print(f"  CIC-IDS2017 → CSE-CIC-IDS2018 F1: {f1:.4f}")
print(f"  （源域 F1: 0.9730）")
if f1 > 0:
    print(f"  性能下降: {0.9730 - f1:.4f}")

print("\n实验B4完成。")