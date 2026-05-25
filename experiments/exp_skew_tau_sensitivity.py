"""
偏度阈值敏感性实验 - 全向量化版本
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import glob, os, time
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

X_windows = X_crop.reshape(n_windows, WINDOW_SIZE, -1)  # (n_windows, 30, D)
y_windows = np.array([1 if y_crop[i*WINDOW_SIZE:(i+1)*WINDOW_SIZE].sum() / WINDOW_SIZE >= MALICIOUS_THRESH else 0
                       for i in range(n_windows)])
print(f"窗口数: {len(y_windows)}, D={X_windows.shape[-1]}, 恶意比例: {y_windows.mean():.3f}")

X_tr, X_t, y_tr, y_t = train_test_split(X_windows, y_windows, test_size=0.2, random_state=SEED, stratify=y_windows)
X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)
print(f"Train: {len(y_tr)}, Val: {len(y_va)}, Test: {len(y_te)}")

D = X_windows.shape[-1]

# ==================== 向量化统计量计算 ====================
def compute_all_stats_vectorized(X, high_skew_mask):
    """
    X: (n, 30, D)
    high_skew_mask: (D,) 布尔数组，True表示该特征使用高级统计量(skew/kurt)
    返回: (n, K) 特征矩阵
    """
    n, N, D = X.shape

    # ===== 基础统计量（全部向量化） =====
    mean_v = np.mean(X, axis=1)                      # (n, D)
    std_v = np.std(X, axis=1, ddof=1)                # (n, D)
    max_v = np.max(X, axis=1)                        # (n, D)
    min_v = np.min(X, axis=1)                        # (n, D)
    p25_v = np.percentile(X, 25, axis=1)             # (n, D)
    p50_v = np.percentile(X, 50, axis=1)             # (n, D)
    p75_v = np.percentile(X, 75, axis=1)             # (n, D)
    range_v = max_v - min_v                          # (n, D)
    cv_v = std_v / (mean_v + 1e-9)                   # (n, D)

    # 基础统计量拼接（所有特征，9D 维）
    features_list = [mean_v, std_v, max_v, min_v, p25_v, p50_v, p75_v, range_v, cv_v]

    # 高级统计量：只对高偏度特征计算
    if np.any(high_skew_mask):
        X_high = X[:, :, high_skew_mask]                  # (n, 30, d_high)
        mean_high = mean_v[:, high_skew_mask]              # (n, d_high)
        std_high = std_v[:, high_skew_mask] + 1e-9         # (n, d_high)

        # 标准化后计算偏度和峰度
        z = (X_high - mean_high[:, np.newaxis, :]) / std_high[:, np.newaxis, :]  # (n, 30, d_high)
        skew_high = np.mean(z ** 3, axis=1)                # (n, d_high)
        kurt_high = np.mean(z ** 4, axis=1) - 3            # (n, d_high)

        features_list.append(skew_high)
        features_list.append(kurt_high)

    # 拼接为 (n, K)
    features = np.concatenate(features_list, axis=1)
    return features

# ==================== 敏感性实验 ====================
tau_list = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
results = []

for tau in tau_list:
    t0 = time.time()
    print(f"\n处理 τ={tau}...", flush=True)

    # 计算偏度阈值掩码
    skew_abs = np.zeros(D)
    for d in range(D):
        vals = X_tr[:, :, d].flatten()
        skew_abs[d] = np.abs(skew(vals))
    high_skew_mask = skew_abs >= tau

    # 正确计算特征维度：每个高偏度特征产 11 个统计量，低偏度产 9 个
    dim = high_skew_mask.sum() * 11 + (~high_skew_mask).sum() * 9
    print(f"  高偏度特征数: {high_skew_mask.sum()}/{D}, 特征维度: {dim}", flush=True)

    # 构建特征
    X_tr_feat = compute_all_stats_vectorized(X_tr, high_skew_mask)
    X_va_feat = compute_all_stats_vectorized(X_va, high_skew_mask)
    X_te_feat = compute_all_stats_vectorized(X_te, high_skew_mask)
    print(f"  特征构建: {time.time()-t0:.1f}s", flush=True)

    model = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=10,
        learning_rate=0.05,
        random_state=SEED,
        verbose=-1
    )
    t1 = time.time()
    model.fit(
        X_tr_feat, y_tr,
        eval_set=[(X_va_feat, y_va)],
        eval_metric='binary_logloss',
        callbacks=[lgb.early_stopping(10)]
    )
    print(f"  训练: {time.time()-t1:.1f}s", flush=True)

    y_pred = model.predict(X_te_feat)
    f1 = f1_score(y_te, y_pred)
    results.append((tau, dim, f1))
    print(f"  F1: {f1:.4f}", flush=True)

# ==================== 输出 ====================
print("\n" + "=" * 50)
print("偏度阈值敏感性实验结果")
print("=" * 50)
print(f"{'τ':<6} {'特征维度':<10} {'F1':<8}")
print("-" * 24)
for tau, dim, f1 in results:
    print(f"{tau:<6} {dim:<10} {f1:<8.4f}")

best = max(results, key=lambda x: x[2])
print(f"\n最优: τ={best[0]}, 维度={best[1]}, F1={best[2]:.4f}")