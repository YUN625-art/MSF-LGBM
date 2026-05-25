"""
补充实验一：统计量消融实验
比较不同统计量组合在CIC-IDS2017上的F1
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import glob, os, time, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("补充实验一：统计量消融实验")
print("=" * 60)

SEED = 42
np.random.seed(SEED)
WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
IDS2017_PATH = "data/CICIDS2017/"

# ==================== 数据加载 ====================
def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

def load_cic_csv(path, label_col):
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
    df.columns = [col.strip() for col in df.columns]
    label_col_clean = label_col.strip()
    y = df[label_col_clean].apply(label_binary).values

    numeric_cols = []
    exclude_cols = {label_col, 'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
                    'Source IP', 'Destination IP', 'SimillarHTTP',
                    'Fwd Header Length', 'Bwd Header Length'}
    for col in df.columns:
        if col in exclude_cols:
            continue
        converted = pd.to_numeric(df[col], errors='coerce')
        valid_ratio = converted.notna().sum() / len(df)
        if valid_ratio > 0.8:
            numeric_cols.append(col)
    print(f"  可用数值特征: {len(numeric_cols)}")

    X = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, col in enumerate(numeric_cols):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y

# ==================== 可配置的窗口特征构建 ====================
def compute_window_features(X, y, window_size=30, stat_types=None):
    """
    stat_types: 要计算的统计量列表
    """
    if stat_types is None:
        stat_types = ['mean']

    n_features = X.shape[1]
    n_windows = len(X) // window_size
    windows_X, windows_y = [], []

    for start in range(0, n_windows * window_size, window_size):
        win_X = X[start:start + window_size]
        win_y = y[start:start + window_size]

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
                    m = np.mean(col)
                    s = np.std(col)
                    skew[j] = np.mean(((col - m) / (s + 1e-9)) ** 3) if s > 1e-9 else 0.0
                feat_list.append(skew)
            elif stat == 'kurt':
                kurt = np.zeros(n_features)
                for j in range(n_features):
                    col = win_X[:, j]
                    m = np.mean(col)
                    s = np.std(col)
                    kurt[j] = np.mean(((col - m) / (s + 1e-9)) ** 4) - 3 if s > 1e-9 else 0.0
                feat_list.append(kurt)
            elif stat == 'range':
                feat_list.append(np.max(win_X, axis=0) - np.min(win_X, axis=0))
            elif stat == 'cv':
                feat_list.append(np.std(win_X, axis=0) / (np.mean(win_X, axis=0) + 1e-9))

        windows_X.append(np.concatenate(feat_list))
        malicious_ratio = win_y.sum() / len(win_y)
        windows_y.append(1 if malicious_ratio >= MALICIOUS_THRESH else 0)

    return np.array(windows_X, dtype=np.float32), np.array(windows_y)


# ==================== 主程序 ====================
print("\n加载 CIC-IDS2017 数据...")
X, y = load_cic_csv(IDS2017_PATH, ' Label')

# 定义要测试的统计量组合
combinations = {
    "仅均值": ['mean'],
    "均值+标准差": ['mean', 'std'],
    "+分位数": ['mean', 'std', 'p25', 'p50', 'p75'],
    "+极值": ['mean', 'std', 'p25', 'p50', 'p75', 'max', 'min'],
    "+变异系数": ['mean', 'std', 'p25', 'p50', 'p75', 'max', 'min', 'cv', 'range'],
    "完整12种（本文）": ['mean', 'std', 'max', 'min', 'p25', 'p50', 'p75', 'skew', 'kurt', 'range', 'cv', 'std']
}

results = []

for name, stat_list in combinations.items():
    print(f"\n{'='*40}")
    print(f"测试: {name}")
    print(f"  统计量: {stat_list}")

    Xw, yw = compute_window_features(X, y, WINDOW_SIZE, stat_list)
    print(f"  窗口数: {len(yw)}, 特征维度: {Xw.shape[1]}")

    X_tr, X_t, y_tr, y_t = train_test_split(Xw, yw, test_size=0.2, random_state=SEED, stratify=yw)
    X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)

    model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=10, learning_rate=0.05,
        random_state=SEED, n_jobs=-1, verbose=-1
    )

    start_time = time.time()
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric='binary_logloss',
        callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)]
    )
    train_time = time.time() - start_time

    preds = model.predict(X_te)
    f1 = f1_score(y_te, preds)
    results.append((name, Xw.shape[1], f1, train_time))
    print(f"  >>> F1: {f1:.4f}, 训练时间: {train_time:.1f}s")

# ==================== 结果汇总 ====================
print("\n" + "=" * 60)
print("补充实验一 结果汇总")
print("=" * 60)
print(f"{'统计量组合':<25} {'维度':<8} {'F1':<10} {'训练时间':<10}")
print("-" * 53)
for name, dim, f1, t in results:
    print(f"{name:<25} {dim:<8} {f1:<10.4f} {t:<10.1f}s")

print("\n实验完成。")