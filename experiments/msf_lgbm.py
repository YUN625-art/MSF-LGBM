"""
实验：MSF-LGBM（多粒度统计特征 + LightGBM）
使用完整84维特征，构建窗口后提取12种统计量，LightGBM分类
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import time, glob, os, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("MSF-LGBM 实验")
print("=" * 60)

# 路径配置
IDS2017_PATH = "data/CICIDS2017/"
IDS2018_PATH = "data/CICIDS2018/"
UNSW_PATH = "data/NUSW-NB15/"

WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
SEED = 42
np.random.seed(SEED)

# ==================== 工具函数 ====================
def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

def load_cic_csv(path, label_col, sample_size=None, dataset_name=""):
    """加载CIC数据集，兼容CIC-IDS2017和CSE-CIC-IDS2018的不同列名格式"""
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    df_list = []
    for f in files:
        try:
            df_temp = pd.read_csv(f, low_memory=False, encoding='utf-8')
            df_list.append(df_temp)
        except:
            try:
                df_temp = pd.read_csv(f, low_memory=False, encoding='latin-1')
                df_list.append(df_temp)
            except:
                pass

    df = pd.concat(df_list, ignore_index=True)
    print(f"  原始记录数: {len(df)}")
    print(f"  原始列数: {len(df.columns)}")

    # 清理列名：去除首尾空格
    df.columns = [col.strip() for col in df.columns]

    # 标签二值化 - 修复：清理后的列名也需要strip
    label_col_clean = label_col.strip()
    y = df[label_col_clean].apply(label_binary).values

    # 提取数值特征列（使用errors='coerce'而非'raise'，更鲁棒）
    numeric_cols = []
    exclude_cols = {label_col, 'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
                    'Source IP', 'Destination IP', 'SimillarHTTP',
                    'Fwd Header Length', 'Bwd Header Length'}

    for col in df.columns:
        if col in exclude_cols:
            continue
        # 尝试转换为数值，使用coerce将非数值转为NaN
        converted = pd.to_numeric(df[col], errors='coerce')
        # 如果至少80%的值可以转换为数值，则保留该列
        valid_ratio = converted.notna().sum() / len(df)
        if valid_ratio > 0.8:
            numeric_cols.append(col)

    print(f"  可用数值特征: {len(numeric_cols)}")

    # 先采样（避免内存问题）
    if sample_size and len(df) > sample_size:
        idx = np.random.choice(len(df), sample_size, replace=False)
        df = df.iloc[idx].reset_index(drop=True)
        y = y[idx]

    # 构建特征矩阵
    X = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, col in enumerate(numeric_cols):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y, numeric_cols

def load_unsw_csv(path, sample_size=500000):
    """加载UNSW-NB15数据集"""
    dfs = [pd.read_csv(os.path.join(path, f"UNSW-NB15_{i}.csv"), header=None) for i in range(1,5)]
    df = pd.concat(dfs, ignore_index=True)
    print(f"  原始记录数: {len(df)}")

    # 标签列（最后一列）
    y = df.iloc[:, -1].apply(lambda x: 1 if int(x) == 1 else 0).values

    # 提取数值列（前42列）
    numeric_cols = []
    for i in range(df.shape[1] - 2):  # 排除最后两列（attack_cat和label）
        try:
            pd.to_numeric(df.iloc[:, i], errors='raise')
            numeric_cols.append(i)
        except:
            pass

    X = df.iloc[:, numeric_cols].fillna(0).values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if sample_size and len(X) > sample_size:
        idx = np.random.choice(len(X), sample_size, replace=False)
        X, y = X[idx], y[idx]

    return X, y, [f"feat_{i}" for i in range(len(numeric_cols))]

# ==================== 多粒度统计特征构建 ====================
def compute_window_features(X, y, window_size=30):
    """
    对每个窗口计算12种统计量，返回窗口级特征矩阵
    """
    n_features = X.shape[1]
    n_windows = len(X) // window_size

    feature_names = []
    for feat_idx in range(n_features):
        base = f"F{feat_idx}"
        feature_names.extend([
            f"{base}_mean", f"{base}_std", f"{base}_max", f"{base}_min",
            f"{base}_p25", f"{base}_p50", f"{base}_p75",
            f"{base}_skew", f"{base}_kurt", f"{base}_range",
            f"{base}_std_dev", f"{base}_cv"
        ])

    windows_X = []
    windows_y = []

    for start in range(0, n_windows * window_size, window_size):
        win_X = X[start:start + window_size]
        win_y = y[start:start + window_size]

        # 12种统计量
        mean_vals = np.mean(win_X, axis=0)
        std_vals = np.std(win_X, axis=0)
        max_vals = np.max(win_X, axis=0)
        min_vals = np.min(win_X, axis=0)
        p25_vals = np.percentile(win_X, 25, axis=0)
        p50_vals = np.percentile(win_X, 50, axis=0)
        p75_vals = np.percentile(win_X, 75, axis=0)

        # 偏度
        skew_vals = np.zeros(n_features)
        for j in range(n_features):
            col = win_X[:, j]
            m = np.mean(col)
            s = np.std(col)
            if s > 1e-9:
                skew_vals[j] = np.mean(((col - m) / s) ** 3)
            else:
                skew_vals[j] = 0.0

        # 峰度
        kurt_vals = np.zeros(n_features)
        for j in range(n_features):
            col = win_X[:, j]
            m = np.mean(col)
            s = np.std(col)
            if s > 1e-9:
                kurt_vals[j] = np.mean(((col - m) / s) ** 4) - 3
            else:
                kurt_vals[j] = 0.0

        range_vals = max_vals - min_vals
        std_dev_vals = std_vals  # 同上，保留
        cv_vals = std_vals / (mean_vals + 1e-9)

        win_feat = np.concatenate([
            mean_vals, std_vals, max_vals, min_vals,
            p25_vals, p50_vals, p75_vals,
            skew_vals, kurt_vals, range_vals,
            std_dev_vals, cv_vals
        ])

        windows_X.append(win_feat)
        malicious_ratio = win_y.sum() / len(win_y)
        windows_y.append(1 if malicious_ratio >= MALICIOUS_THRESH else 0)

    return np.array(windows_X, dtype=np.float32), np.array(windows_y), feature_names


# ==================== 主程序 ====================
print("\n[1/3] 加载 CIC-IDS2017...")
X_17, y_17, cols_17 = load_cic_csv(IDS2017_PATH, ' Label')
print("[2/3] 加载 CSE-CIC-IDS2018...")
X_18, y_18, cols_18 = load_cic_csv(IDS2018_PATH, 'Label', sample_size=2000000)
print("[3/3] 加载 UNSW-NB15...")
X_unsw, y_unsw, cols_unsw = load_unsw_csv(UNSW_PATH)

# 构建窗口特征
print("\n构建窗口特征...")
Xw_17, yw_17, feat_names_17 = compute_window_features(X_17, y_17)
print(f"  CIC-IDS2017: {Xw_17.shape[0]} 窗口, {Xw_17.shape[1]} 维特征")
Xw_18, yw_18, feat_names_18 = compute_window_features(X_18, y_18)
print(f"  CSE-CIC-IDS2018: {Xw_18.shape[0]} 窗口, {Xw_18.shape[1]} 维特征")
Xw_unsw, yw_unsw, feat_names_unsw = compute_window_features(X_unsw, y_unsw)
print(f"  UNSW-NB15: {Xw_unsw.shape[0]} 窗口, {Xw_unsw.shape[1]} 维特征")

# 分层随机划分 + 训练LightGBM
datasets = {
    "CIC-IDS2017": (Xw_17, yw_17),
    "CSE-CIC-IDS2018": (Xw_18, yw_18),
    "UNSW-NB15": (Xw_unsw, yw_unsw)
}

results = {}

for name, (X, y) in datasets.items():
    print(f"\n--- {name} ---")
    X_tr, X_t, y_tr, y_t = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)
    print(f"  Train: {len(y_tr)}, Val: {len(y_va)}, Test: {len(y_te)}")

    # LightGBM
    model = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=10,
        learning_rate=0.05,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1
    )

    start = time.time()
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              eval_metric='binary_logloss',
              callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])
    train_time = time.time() - start

    # 测试
    preds = model.predict(X_te)
    test_f1 = f1_score(y_te, preds)
    test_acc = accuracy_score(y_te, preds)
    test_prec = precision_score(y_te, preds)
    test_rec = recall_score(y_te, preds)

    results[name] = (test_f1, test_acc, test_prec, test_rec, train_time)
    print(f"  Test F1: {test_f1:.4f}, Acc: {test_acc:.4f}, Prec: {test_prec:.4f}, Rec: {test_rec:.4f}")
    print(f"  训练耗时: {train_time:.1f}s")

# ==================== 结果汇总 ====================
print("\n" + "=" * 60)
print("MSF-LGBM 实验结果汇总")
print("=" * 60)
print(f"{'数据集':<22} {'F1':<8} {'Acc':<8} {'Prec':<8} {'Recall':<8} {'Time':<8}")
for name, (f1, acc, prec, rec, t) in results.items():
    print(f"{name:<22} {f1:<8.4f} {acc:<8.4f} {prec:<8.4f} {rec:<8.4f} {t:<8.0f}s")

print("\n实验完成。")