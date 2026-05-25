"""
补充实验C3：长尾分布量化分析
计算Top10重要特征的偏度和峰度
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import glob, os, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("补充实验C3：长尾分布量化分析")
print("=" * 60)

SEED = 42
np.random.seed(SEED)
WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
IDS2017_PATH = "data/CICIDS2017/"

def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

def load_cic_csv(path, label_col):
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
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), y, numeric_cols

def compute_full_features(X, y, window_size=30):
    """完整12种统计量，同时返回每个统计量的名称"""
    stat_types = ['mean', 'std', 'max', 'min', 'p25', 'p50', 'p75',
                  'skew', 'kurt', 'range', 'cv', 'std_dev']
    n_features = X.shape[1]
    n_windows = len(X) // window_size
    Xw, yw, feat_names = [], [], []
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
            elif stat == 'std_dev':
                feat_list.append(np.std(win_X, axis=0))
        Xw.append(np.concatenate(feat_list))
        r = win_y.sum() / len(win_y)
        yw.append(1 if r >= MALICIOUS_THRESH else 0)

    # 构建特征名称列表
    for j in range(n_features):
        base = numeric_cols[j] if j < len(numeric_cols) else f"feat{j}"
        for stat in stat_types:
            feat_names.append(f"{base}_{stat}")

    return np.array(Xw, dtype=np.float32), np.array(yw), feat_names


# ==================== 主程序 ====================
print("\n加载 CIC-IDS2017...")
X, y, numeric_cols = load_cic_csv(IDS2017_PATH, ' Label')

print("构建窗口特征...")
Xw, yw, feat_names = compute_full_features(X, y)
print(f"  特征维度: {Xw.shape[1]}")

# 训练LightGBM获取特征重要性
X_tr, X_va, y_tr, y_va = train_test_split(Xw, yw, test_size=0.2, random_state=SEED, stratify=yw)

model = lgb.LGBMClassifier(
    n_estimators=200, max_depth=10, learning_rate=0.05,
    random_state=SEED, n_jobs=-1, verbose=-1
)
model.fit(X_tr, y_tr)

importances = model.feature_importances_
sorted_idx = np.argsort(importances)[::-1]

# 取前10个最重要特征
top10_idx = sorted_idx[:10]
print(f"\nTop10重要特征的长尾分布分析:")
print(f"{'排名':<6} {'特征名':<45} {'偏度':<10} {'峰度':<10} {'长尾?':<8}")
print("-" * 79)

for rank, idx in enumerate(top10_idx):
    feat_vals = Xw[:, idx]
    m = np.mean(feat_vals)
    s = np.std(feat_vals)
    if s > 1e-9:
        skew_val = np.mean(((feat_vals - m) / s) ** 3)
        kurt_val = np.mean(((feat_vals - m) / s) ** 4) - 3
    else:
        skew_val = 0.0
        kurt_val = 0.0

    # 正态分布：偏度≈0，峰度≈0（excess kurtosis）
    is_long_tail = abs(skew_val) > 1.0 or kurt_val > 2.0
    tail_label = "是" if is_long_tail else ""

    feat_name = feat_names[idx] if idx < len(feat_names) else f"feat_{idx}"
    # 截断过长的特征名
    if len(feat_name) > 43:
        feat_name = feat_name[:40] + "..."

    print(f"{rank+1:<6} {feat_name:<45} {skew_val:<10.4f} {kurt_val:<10.4f} {tail_label:<8}")

print("\n注：正态分布的偏度≈0，峰度(excess kurtosis)≈0")
print("   |偏度|>1.0 或 峰度>2.0 → 显著长尾分布")

print("\n实验C3完成。")