"""
P1-3: LightGBM 超参数网格搜索 - CIC-IDS2017
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import glob, os, time, itertools
import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

# ==================== 数据加载 ====================
IDS2017_PATH = "data/CICIDS2017/"
WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1

def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

files = sorted(glob.glob(os.path.join(IDS2017_PATH, "*.csv")))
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
y = df['Label'].apply(label_binary).values

exclude_cols = {'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
                'Source IP', 'Destination IP', 'SimillarHTTP',
                'Fwd Header Length', 'Bwd Header Length', 'Label'}
numeric_cols = []
for col in df.columns:
    if col in exclude_cols:
        continue
    converted = pd.to_numeric(df[col], errors='coerce')
    if converted.notna().sum() / len(df) > 0.8:
        numeric_cols.append(col)

X_raw = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
for i, col in enumerate(numeric_cols):
    X_raw[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
print(f"原始数据: {X_raw.shape[0]} 行, {X_raw.shape[1]} 维特征")

# ==================== 窗口化 ====================
n = len(X_raw)
n_windows = n // WINDOW_SIZE
X_crop = X_raw[:n_windows * WINDOW_SIZE]
y_crop = y[:n_windows * WINDOW_SIZE]

X_windows = X_crop.reshape(n_windows, WINDOW_SIZE, -1)
y_windows = np.array([1 if y_crop[i*WINDOW_SIZE:(i+1)*WINDOW_SIZE].sum() / WINDOW_SIZE >= MALICIOUS_THRESH else 0
                       for i in range(n_windows)])
print(f"窗口数: {len(y_windows)}, D={X_windows.shape[-1]}, 恶意比例: {y_windows.mean():.3f}")

# 划分（8:1:1）
X_tr, X_t, y_tr, y_t = train_test_split(
    X_windows, y_windows, test_size=0.2, random_state=SEED, stratify=y_windows
)
X_va, X_te, y_va, y_te = train_test_split(
    X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t
)
print(f"Train: {len(y_tr)}, Val: {len(y_va)}, Test: {len(y_te)}")

D = X_windows.shape[-1]

# ==================== 偏度阈值掩码（固定 τ=0.3） ====================
skew_abs = np.zeros(D)
for d in range(D):
    vals = X_tr[:, :, d].flatten()
    skew_abs[d] = np.abs(skew(vals))
TAU = 0.3
high_skew_mask = skew_abs >= TAU

def compute_stats_vectorized(X, high_skew_mask):
    n, N, D = X.shape
    mean_v = np.mean(X, axis=1)
    std_v = np.std(X, axis=1, ddof=1)
    max_v = np.max(X, axis=1)
    min_v = np.min(X, axis=1)
    p25_v = np.percentile(X, 25, axis=1)
    p50_v = np.percentile(X, 50, axis=1)
    p75_v = np.percentile(X, 75, axis=1)
    range_v = max_v - min_v
    cv_v = std_v / (mean_v + 1e-9)
    flist = [mean_v, std_v, max_v, min_v, p25_v, p50_v, p75_v, range_v, cv_v]
    if np.any(high_skew_mask):
        X_high = X[:, :, high_skew_mask]
        mean_h = mean_v[:, high_skew_mask]
        std_h = std_v[:, high_skew_mask] + 1e-9
        z = (X_high - mean_h[:, np.newaxis, :]) / std_h[:, np.newaxis, :]
        skew_h = np.mean(z ** 3, axis=1)
        kurt_h = np.mean(z ** 4, axis=1) - 3
        flist.append(skew_h)
        flist.append(kurt_h)
    return np.concatenate(flist, axis=1).astype(np.float32)

print("构建特征...")
X_tr_feat = compute_stats_vectorized(X_tr, high_skew_mask)
X_va_feat = compute_stats_vectorized(X_va, high_skew_mask)
X_te_feat = compute_stats_vectorized(X_te, high_skew_mask)
print(f"特征维度: {X_tr_feat.shape[1]}")

# ==================== 网格搜索 ====================
param_grid = {
    'n_estimators': [50, 100, 200, 500],
    'max_depth': [5, 10, 15, -1],
    'learning_rate': [0.01, 0.05, 0.1]
}

results = []
for n_est, depth, lr in itertools.product(
    param_grid['n_estimators'],
    param_grid['max_depth'],
    param_grid['learning_rate']
):
    print(f"训练 n_est={n_est}, depth={depth}, lr={lr}...", end=' ')
    model = lgb.LGBMClassifier(
        n_estimators=n_est,
        max_depth=depth,
        learning_rate=lr,
        random_state=SEED,
        verbose=-1
    )
    t0 = time.time()
    model.fit(
        X_tr_feat, y_tr,
        eval_set=[(X_va_feat, y_va)],
        eval_metric='binary_logloss',
        callbacks=[lgb.early_stopping(10)]
    )
    train_time = time.time() - t0
    # 验证集 F1
    y_va_pred = model.predict(X_va_feat)
    val_f1 = f1_score(y_va, y_va_pred)
    # 测试集 F1
    y_te_pred = model.predict(X_te_feat)
    te_f1 = f1_score(y_te, y_te_pred)
    results.append((n_est, depth, lr, val_f1, te_f1, train_time))
    print(f"Val F1={val_f1:.4f}, Test F1={te_f1:.4f}, Time={train_time:.1f}s")

# ==================== 输出表格 ====================
print("\n" + "=" * 70)
print("超参数敏感性分析结果")
print("=" * 70)

# 按超参数分组输出
def print_group(header, key_idx, key_name):
    print(f"\n{header}:")
    print(f"  {key_name:<15} {'验证F1':<10} {'测试F1':<10} {'耗时(s)':<10}")
    vals = sorted(set(r[key_idx] for r in results), key=lambda x: (x != -1, x))
    for v in vals:
        subset = [r for r in results if r[key_idx] == v]
        avg_val = np.mean([r[3] for r in subset])
        avg_te = np.mean([r[4] for r in subset])
        avg_time = np.mean([r[5] for r in subset])
        print(f"  {str(v):<15} {avg_val:<10.4f} {avg_te:<10.4f} {avg_time:<10.1f}")

print_group("树数量", 0, "n_estimators")
print_group("最大深度", 1, "max_depth")
print_group("学习率", 2, "learning_rate")

# 最佳组合
best = max(results, key=lambda x: x[3])  # 按验证F1排序
print(f"\n最佳组合: n_estimators={best[0]}, max_depth={best[1]}, learning_rate={best[2]}")
print(f"  验证F1={best[3]:.4f}, 测试F1={best[4]:.4f}, 耗时={best[5]:.1f}s")

# 输出所有组合详情
print("\n" + "=" * 70)
print("完整网格搜索结果（验证F1降序）")
print("=" * 70)
results_sorted = sorted(results, key=lambda x: -x[3])
for r in results_sorted:
    print(f"n={r[0]}, depth={r[1]}, lr={r[2]}: Val F1={r[3]:.4f}, Test F1={r[4]:.4f}")