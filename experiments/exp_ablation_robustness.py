"""
补充实验三：训练集规模鲁棒性测试
用不同比例的训练数据训练，观察F1变化
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import glob, os, time, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("补充实验三：训练集规模鲁棒性测试")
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
        if converted.notna().sum() / len(df) > 0.8:
            numeric_cols.append(col)
    X = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, col in enumerate(numeric_cols):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), y

# ==================== 完整12种统计量特征构建 ====================
def compute_full_features(X, y, window_size=30):
    stat_types = ['mean', 'std', 'max', 'min', 'p25', 'p50', 'p75',
                  'skew', 'kurt', 'range', 'cv', 'std']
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
        windows_X.append(np.concatenate(feat_list))
        r = win_y.sum() / len(win_y)
        windows_y.append(1 if r >= MALICIOUS_THRESH else 0)
    return np.array(windows_X, dtype=np.float32), np.array(windows_y)

# ==================== 主程序 ====================
print("加载 CIC-IDS2017 并构建窗口特征...")
X, y = load_cic_csv(IDS2017_PATH, ' Label')
Xw, yw = compute_full_features(X, y)
print(f"窗口数: {len(yw)}, 特征维度: {Xw.shape[1]}")

# 先固定测试集（20%），剩余80%用于不同比例的训练
X_train_val, X_test, y_train_val, y_test = train_test_split(
    Xw, yw, test_size=0.2, random_state=SEED, stratify=yw
)
print(f"训练+验证集: {len(y_train_val)}, 测试集: {len(y_test)}")

train_ratios = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
results = []

for ratio in train_ratios:
    # 从训练+验证集中按比例采样训练集
    if ratio < 1.0:
        X_tr, _, y_tr, _ = train_test_split(
            X_train_val, y_train_val, train_size=ratio,
            random_state=SEED, stratify=y_train_val
        )
    else:
        X_tr, y_tr = X_train_val, y_train_val

    # 验证集使用固定大小（训练集的20%）
    X_tr_final, X_va, y_tr_final, y_va = train_test_split(
        X_tr, y_tr, test_size=0.2, random_state=SEED, stratify=y_tr
    )

    print(f"\n训练比例: {int(ratio*100)}% ({len(y_tr_final)}条)")

    model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=10, learning_rate=0.05,
        random_state=SEED, n_jobs=-1, verbose=-1
    )

    start_time = time.time()
    model.fit(
        X_tr_final, y_tr_final,
        eval_set=[(X_va, y_va)],
        eval_metric='binary_logloss',
        callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)]
    )
    train_time = time.time() - start_time

    preds = model.predict(X_test)
    f1 = f1_score(y_test, preds)
    results.append((int(ratio*100), len(y_tr_final), f1, train_time))
    print(f"  >>> F1: {f1:.4f}, 训练时间: {train_time:.1f}s")

# ==================== 结果汇总 ====================
print("\n" + "=" * 60)
print("训练集规模鲁棒性测试结果")
print("=" * 60)
print(f"{'训练比例':<10} {'训练样本':<10} {'F1':<10} {'训练时间':<10}")
print("-" * 40)
for ratio, samples, f1, t in results:
    print(f"{ratio:<10}% {samples:<10} {f1:<10.4f} {t:<10.1f}s")

print("\n实验完成。")