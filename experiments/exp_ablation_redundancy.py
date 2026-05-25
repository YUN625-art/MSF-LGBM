"""
补充实验二：特征冗余分析
用前N个最重要特征重新训练，测试F1
"""
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import pandas as pd
import glob, os, time, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("补充实验二：特征冗余分析")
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

def compute_full_features(X, y, window_size=30):
    """用完整12种统计量构建特征"""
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

# 加载数据并构建特征
print("加载 CIC-IDS2017 并构建窗口特征...")
X, y = load_cic_csv(IDS2017_PATH, ' Label')
Xw, yw = compute_full_features(X, y)
print(f"窗口数: {len(yw)}, 特征维度: {Xw.shape[1]}")

# 分层划分
X_tr, X_t, y_tr, y_t = train_test_split(Xw, yw, test_size=0.2, random_state=SEED, stratify=yw)
X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)
print(f"训练: {len(y_tr)}, 验证: {len(y_va)}, 测试: {len(y_te)}")

# 先用全量特征训练，获取特征重要性排序
print("训练全量特征模型，获取特征重要性...")
model_full = lgb.LGBMClassifier(
    n_estimators=200, max_depth=10, learning_rate=0.05,
    random_state=SEED, n_jobs=-1, verbose=-1
)
model_full.fit(X_tr, y_tr)

importances = model_full.feature_importances_
sorted_idx = np.argsort(importances)[::-1]

# 用不同数量的最重要特征重新训练
top_k_list = [10, 20, 30, 50, 100, 200, 500, 912]
results = []

for k in top_k_list:
    selected_idx = sorted_idx[:k]
    X_tr_sub = X_tr[:, selected_idx]
    X_va_sub = X_va[:, selected_idx]
    X_te_sub = X_te[:, selected_idx]

    model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=10, learning_rate=0.05,
        random_state=SEED, n_jobs=-1, verbose=-1
    )
    model.fit(X_tr_sub, y_tr, eval_set=[(X_va_sub, y_va)],
              eval_metric='binary_logloss',
              callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])
    preds = model.predict(X_te_sub)
    f1 = f1_score(y_te, preds)
    results.append((k, f1))
    print(f"  前{k}个特征, F1: {f1:.4f}")

# 汇总
print("\n" + "=" * 60)
print("特征冗余分析结果")
print("=" * 60)
print(f"{'特征数':<10} {'F1':<8}")
for k, f1 in results:
    print(f"{k:<10} {f1:<8.4f}")

print("\n实验完成。")