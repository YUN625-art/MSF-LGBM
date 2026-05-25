"""
P1-4: 域偏移量化 —— CIC-IDS2017 vs CIC-IDS2018 的 Wasserstein 距离（列名标准化版）
"""
import numpy as np
import pandas as pd
from scipy.stats import skew, wasserstein_distance
from sklearn.model_selection import train_test_split
import glob, os
import warnings
warnings.filterwarnings('ignore')

WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
TAU = 0.3
IDS2017_PATH = "data/CICIDS2017/"
IDS2018_PATH = "data/CICIDS2018/"

# ==================== 列名标准化映射 ====================
# CIC-IDS2017 列名 -> 标准名（用于与 2018 对齐）
COLUMN_RENAME_2017 = {
    'ACK Flag Count': 'ACK Flag Cnt',
    'Destination Port': 'Dst Port',
    'ECE Flag Count': 'ECE Flag Cnt',
    'FIN Flag Count': 'FIN Flag Cnt',
    'PSH Flag Count': 'PSH Flag Cnt',
    'RST Flag Count': 'RST Flag Cnt',
    'SYN Flag Count': 'SYN Flag Cnt',
    'URG Flag Count': 'URG Flag Cnt',
    'Flow Bytes/s': 'Flow Byts/s',
    'Flow Packets/s': 'Flow Pkts/s',
    'Fwd Header Length.1': 'Fwd Header Len',
    'Bwd Header Length': 'Bwd Header Len',
    'Fwd Header Length': 'Fwd Header Len',
    'Bwd Packet Length Max': 'Bwd Pkt Len Max',
    'Bwd Packet Length Mean': 'Bwd Pkt Len Mean',
    'Bwd Packet Length Min': 'Bwd Pkt Len Min',
    'Bwd Packet Length Std': 'Bwd Pkt Len Std',
    'Fwd Packet Length Max': 'Fwd Pkt Len Max',
    'Fwd Packet Length Mean': 'Fwd Pkt Len Mean',
    'Fwd Packet Length Min': 'Fwd Pkt Len Min',
    'Fwd Packet Length Std': 'Fwd Pkt Len Std',
    'Bwd Packets/s': 'Bwd Pkts/s',
    'Fwd Packets/s': 'Fwd Pkts/s',
    'Bwd Avg Bulk Rate': 'Bwd Blk Rate Avg',
    'Bwd Avg Bytes/Bulk': 'Bwd Byts/b Avg',
    'Bwd Avg Packets/Bulk': 'Bwd Pkts/b Avg',
    'Fwd Avg Bulk Rate': 'Fwd Blk Rate Avg',
    'Fwd Avg Bytes/Bulk': 'Fwd Byts/b Avg',
    'Fwd Avg Packets/Bulk': 'Fwd Pkts/b Avg',
    'Bwd IAT Total': 'Bwd IAT Tot',
    'Fwd IAT Total': 'Fwd IAT Tot',
    'Average Packet Size': 'Pkt Size Avg',
    'Avg Bwd Segment Size': 'Bwd Seg Size Avg',
    'Avg Fwd Segment Size': 'Fwd Seg Size Avg',
    'Packet Length Mean': 'Pkt Len Mean',
    'Packet Length Std': 'Pkt Len Std',
    'Packet Length Variance': 'Pkt Len Var',
    'Max Packet Length': 'Pkt Len Max',
    'Min Packet Length': 'Pkt Len Min',
    'Total Backward Packets': 'Tot Bwd Pkts',
    'Total Fwd Packets': 'Tot Fwd Pkts',
    'Total Length of Bwd Packets': 'TotLen Bwd Pkts',
    'Total Length of Fwd Packets': 'TotLen Fwd Pkts',
    'Subflow Bwd Bytes': 'Subflow Bwd Byts',
    'Subflow Fwd Bytes': 'Subflow Fwd Byts',
    'Subflow Bwd Packets': 'Subflow Bwd Pkts',
    'Subflow Fwd Packets': 'Subflow Fwd Pkts',
    'Init_Win_bytes_backward': 'Init Bwd Win Byts',
    'Init_Win_bytes_forward': 'Init Fwd Win Byts',
    'act_data_pkt_fwd': 'Fwd Act Data Pkts',
    'min_seg_size_forward': 'Fwd Seg Size Min',
}

def standardize_columns(df, rename_map):
    """对列名进行标准化映射"""
    new_names = {}
    for col in df.columns:
        stripped = col.strip()
        if stripped in rename_map:
            new_names[col] = rename_map[stripped]
        else:
            new_names[col] = stripped
    return df.rename(columns=new_names)

# ==================== 数据加载 ====================
def load_and_clean(path, rename_map, sample_ratio=0.5):
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    df_list = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False, encoding='utf-8')
            if sample_ratio and sample_ratio < 1.0:
                df = df.sample(frac=sample_ratio, random_state=42)
            df_list.append(df)
        except:
            try:
                df = pd.read_csv(f, low_memory=False, encoding='latin-1')
                if sample_ratio and sample_ratio < 1.0:
                    df = df.sample(frac=sample_ratio, random_state=42)
                df_list.append(df)
            except:
                pass
    df = pd.concat(df_list, ignore_index=True)
    df.columns = [col.strip() for col in df.columns]
    df = standardize_columns(df, rename_map)
    y = df['Label'].apply(lambda s: 0 if ('BENIGN' in str(s).upper()) else 1).values
    exclude_cols = {'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
                    'Source IP', 'Destination IP', 'SimillarHTTP',
                    'Fwd Header Length', 'Bwd Header Length', 'Label'}
    # 检查重复列名
    dupes = set(df.columns[df.columns.duplicated()])
    numeric_cols = []
    for col in df.columns:
        if col in exclude_cols or col in dupes:
            continue
        converted = pd.to_numeric(df[col], errors='coerce')
        if converted.notna().sum() / len(df) > 0.8:
            numeric_cols.append(col)
    X = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, col in enumerate(numeric_cols):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y, numeric_cols

def compute_skew_mask(X_windows):
    D = X_windows.shape[-1]
    skew_abs = np.zeros(D)
    for d in range(D):
        vals = X_windows[:, :, d].flatten()
        skew_abs[d] = np.abs(skew(vals))
    return skew_abs >= TAU

def build_features(X_windows, high_skew_mask):
    n, N, D = X_windows.shape
    mean_v = np.mean(X_windows, axis=1)
    std_v = np.std(X_windows, axis=1, ddof=1)
    max_v = np.max(X_windows, axis=1)
    min_v = np.min(X_windows, axis=1)
    p25_v = np.percentile(X_windows, 25, axis=1)
    p50_v = np.percentile(X_windows, 50, axis=1)
    p75_v = np.percentile(X_windows, 75, axis=1)
    range_v = max_v - min_v
    cv_v = std_v / (mean_v + 1e-9)
    feat_list = [mean_v, std_v, max_v, min_v, p25_v, p50_v, p75_v, range_v, cv_v]
    if np.any(high_skew_mask):
        X_high = X_windows[:, :, high_skew_mask]
        mean_high = mean_v[:, high_skew_mask]
        std_high = std_v[:, high_skew_mask] + 1e-9
        z = (X_high - mean_high[:, np.newaxis, :]) / std_high[:, np.newaxis, :]
        skew_high = np.mean(z ** 3, axis=1)
        kurt_high = np.mean(z ** 4, axis=1) - 3
        feat_list.append(skew_high)
        feat_list.append(kurt_high)
    return np.concatenate(feat_list, axis=1).astype(np.float32)

def windowize(X, y, window_size):
    n = len(X)
    n_windows = n // window_size
    X_crop = X[:n_windows * window_size]
    y_crop = y[:n_windows * window_size]
    X_win = X_crop.reshape(n_windows, window_size, -1)
    y_win = np.array([1 if y_crop[i*window_size:(i+1)*window_size].sum()/window_size >= MALICIOUS_THRESH
                       else 0 for i in range(n_windows)])
    return X_win, y_win

def get_feature_name(col_idx, stat_idx, cols, high_skew_mask, base_stats=9):
    base = ['mean', 'std', 'max', 'min', 'p25', 'p50', 'p75', 'range', 'cv']
    if stat_idx < len(base) and col_idx < len(cols):
        return f"{cols[col_idx]}_{base[stat_idx]}"
    elif col_idx < len(cols) and high_skew_mask[col_idx]:
        if stat_idx == 9:
            return f"{cols[col_idx]}_skew"
        elif stat_idx == 10:
            return f"{cols[col_idx]}_kurt"
    return f"dim{col_idx}_{stat_idx}"

# ==================== 主流程 ====================
print("加载 CIC-IDS2017...")
X_src, y_src, cols_src = load_and_clean(IDS2017_PATH, COLUMN_RENAME_2017, sample_ratio=0.3)
print(f"  原始流数: {len(X_src)}, 特征维数: {X_src.shape[1]}")

print("加载 CIC-IDS2018...")
X_tgt, y_tgt, cols_tgt = load_and_clean(IDS2018_PATH, {}, sample_ratio=0.2)
print(f"  原始流数: {len(X_tgt)}, 特征维数: {X_tgt.shape[1]}")

# 取共同特征列
common_cols = [c for c in cols_src if c in cols_tgt]
print(f"共同特征列: {len(common_cols)}")
src_idx = [cols_src.index(c) for c in common_cols]
tgt_idx = [cols_tgt.index(c) for c in common_cols]
X_src = X_src[:, src_idx]
X_tgt = X_tgt[:, tgt_idx]
cols = common_cols

# 窗口化
X_src_w, y_src_w = windowize(X_src, y_src, WINDOW_SIZE)
X_tgt_w, y_tgt_w = windowize(X_tgt, y_tgt, WINDOW_SIZE)
print(f"源域窗口数: {len(X_src_w)}, 恶意比例: {y_src_w.mean():.3f}")
print(f"目标域窗口数: {len(X_tgt_w)}, 恶意比例: {y_tgt_w.mean():.3f}")

# 偏度掩码
high_skew_mask = compute_skew_mask(X_src_w)
print(f"高偏度特征数: {high_skew_mask.sum()}/{X_src_w.shape[-1]}")

# 构建特征
print("构建特征...")
feat_src = build_features(X_src_w, high_skew_mask)
feat_tgt = build_features(X_tgt_w, high_skew_mask)
print(f"特征维度: {feat_src.shape[1]}")

# ==================== Wasserstein 距离 ====================
print("\n计算各特征维度的标准化 Wasserstein 距离（z-score 归一化）...")
wd = np.zeros(feat_src.shape[1])
for i in range(feat_src.shape[1]):
    # 合并两个分布计算全局均值和标准差，然后分别标准化
    combined = np.concatenate([feat_src[:, i], feat_tgt[:, i]])
    mean = np.mean(combined)
    std = np.std(combined) + 1e-9
    src_std = (feat_src[:, i] - mean) / std
    tgt_std = (feat_tgt[:, i] - mean) / std
    wd[i] = wasserstein_distance(src_std, tgt_std)

top_idx = np.argsort(-wd)
top_k = 10

def get_feature_name_flat(idx, cols, high_skew_mask):
    dim = idx // 11
    stat_idx = idx % 11
    base_stats = ['mean', 'std', 'max', 'min', 'p25', 'p50', 'p75', 'range', 'cv']
    if stat_idx < 9:
        return f"{cols[dim]}_{base_stats[stat_idx]}"
    elif stat_idx == 9 and high_skew_mask[dim]:
        return f"{cols[dim]}_skew"
    elif stat_idx == 10 and high_skew_mask[dim]:
        return f"{cols[dim]}_kurt"
    else:
        return f"{cols[dim]}_unk"

print(f"\n域偏移最大的 {top_k} 个特征（z-score 标准化 WD）：")
print(f"{'排名':<5} {'特征名':<40} {'Wasserstein 距离':<15}")
print("-" * 60)
for rank, idx in enumerate(top_idx[:top_k], 1):
    name = get_feature_name_flat(idx, cols, high_skew_mask)
    print(f"{rank:<5} {name:<40} {wd[idx]:<15.4f}")

print("\n前5个特征（供论文回填）：")
for i, idx in enumerate(top_idx[:5], 1):
    name = get_feature_name_flat(idx, cols, high_skew_mask)
    print(f"  {i}. {name}: {wd[idx]:.4f}")