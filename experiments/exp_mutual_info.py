"""
计算不同统计量组合的互信息增量（CIC-IDS2017）
替代原 Fisher 信息表，作为第三重理论验证
"""
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import glob
import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

# ==================== 1. 加载数据 ====================
print("加载 CIC-IDS2017 ...")
IDS2017_PATH = "data/CICIDS2017/"
files = sorted(glob.glob(IDS2017_PATH + "*.csv"))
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
df.columns = [c.strip() for c in df.columns]

def label_binary(s):
    s = str(s).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

y_flow = df['Label'].apply(label_binary).values

exclude = {'Flow ID', 'Src IP', 'Dst IP', 'Timestamp', 'Source IP', 'Destination IP',
           'SimillarHTTP', 'Fwd Header Length', 'Bwd Header Length', 'Label'}
num_cols = []
for col in df.columns:
    if col in exclude:
        continue
    if pd.to_numeric(df[col], errors='coerce').notna().sum() / len(df) > 0.8:
        num_cols.append(col)

X_raw = np.zeros((len(df), len(num_cols)), dtype=np.float32)
for i, col in enumerate(num_cols):
    X_raw[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

# ==================== 2. 窗口化 ====================
WINDOW_SIZE = 30
n = len(X_raw)
n_windows = n // WINDOW_SIZE
X_crop = X_raw[:n_windows * WINDOW_SIZE]
y_crop = y_flow[:n_windows * WINDOW_SIZE]
X_win_raw = X_crop.reshape(n_windows, WINDOW_SIZE, -1)
y_win = np.array([1 if y_crop[i * WINDOW_SIZE:(i + 1) * WINDOW_SIZE].sum() / WINDOW_SIZE >= 0.1 else 0
                  for i in range(n_windows)])
print(f"窗口数: {n_windows}, 恶意比例: {y_win.mean():.3f}")

# ==================== 3. 选择 Top-10 重要特征的原始维度 ====================
TAU = 0.3
D = X_win_raw.shape[-1]
skew_abs = np.array([np.abs(skew(X_win_raw[:, :, d].flatten())) for d in range(D)])
high_skew_mask = skew_abs >= TAU


def build_features(X_w, mask):
    """构建完整820维特征（τ=0.3前验筛选后）"""
    n, N, D = X_w.shape
    mean_v = np.mean(X_w, axis=1)
    std_v = np.std(X_w, axis=1, ddof=1)
    max_v = np.max(X_w, axis=1)
    min_v = np.min(X_w, axis=1)
    p25_v = np.percentile(X_w, 25, axis=1)
    p50_v = np.percentile(X_w, 50, axis=1)
    p75_v = np.percentile(X_w, 75, axis=1)
    range_v = max_v - min_v
    cv_v = std_v / (mean_v + 1e-9)
    f = [mean_v, std_v, max_v, min_v, p25_v, p50_v, p75_v, range_v, cv_v]
    if np.any(mask):
        Xh = X_w[:, :, mask]
        mh = mean_v[:, mask]
        sh = std_v[:, mask] + 1e-9
        z = (Xh - mh[:, None, :]) / sh[:, None, :]
        f.append(np.mean(z ** 3, axis=1))
        f.append(np.mean(z ** 4, axis=1) - 3)
    return np.concatenate(f, axis=1).astype(np.float32)


X_feat_full = build_features(X_win_raw, high_skew_mask)

# LightGBM 训练获取特征重要性
model = lgb.LGBMClassifier(n_estimators=200, max_depth=10, learning_rate=0.05, random_state=SEED, verbose=-1)
model.fit(X_feat_full, y_win)
importances = model.feature_importances_

# 找到 Top-10 重要特征对应的原始维度索引
dim_importance = np.zeros(D)
for d in range(D):
    n_stats = 11 if high_skew_mask[d] else 9
    offset = sum([11 if high_skew_mask[i] else 9 for i in range(d)])
    dim_importance[d] = importances[offset:offset + n_stats].sum()

top10_dims = np.argsort(-dim_importance)[:10]
print(f"\nTop-10 重要特征的原始维度索引: {top10_dims.tolist()}")

# ==================== 4. 计算不同统计量组合的互信息 ====================
def compute_stat_for_dim(X_w, dim_idx, stats_list):
    """对单个原始维度计算指定统计量，返回 (n_windows, len(stats_list))"""
    col = X_w[:, :, dim_idx]
    feats = []
    for stat in stats_list:
        if stat == 'mean':
            feats.append(np.mean(col, axis=1))
        elif stat == 'std':
            feats.append(np.std(col, axis=1, ddof=1))
        elif stat == 'p25':
            feats.append(np.percentile(col, 25, axis=1))
        elif stat == 'p50':
            feats.append(np.percentile(col, 50, axis=1))
        elif stat == 'p75':
            feats.append(np.percentile(col, 75, axis=1))
        elif stat == 'max':
            feats.append(np.max(col, axis=1))
        elif stat == 'min':
            feats.append(np.min(col, axis=1))
        elif stat == 'range':
            feats.append(np.max(col, axis=1) - np.min(col, axis=1))
        elif stat == 'cv':
            m = np.mean(col, axis=1)
            s = np.std(col, axis=1, ddof=1)
            feats.append(s / (m + 1e-9))
        elif stat == 'skew':
            feats.append(skew(col, axis=1))
        elif stat == 'kurt':
            feats.append(kurtosis(col, axis=1, fisher=True))
    return np.nan_to_num(np.column_stack(feats), nan=0.0, posinf=0.0, neginf=0.0)


stats_combinations = [
    ('仅均值', ['mean']),
    ('+标准差', ['mean', 'std']),
    ('+分位数', ['mean', 'std', 'p25', 'p50', 'p75']),
    ('+极值', ['mean', 'std', 'p25', 'p50', 'p75', 'max', 'min']),
    ('+变异系数', ['mean', 'std', 'p25', 'p50', 'p75', 'max', 'min', 'range', 'cv']),
    ('+偏度/峰度', ['mean', 'std', 'p25', 'p50', 'p75', 'max', 'min', 'range', 'cv', 'skew', 'kurt']),
]

print("\n计算各统计量组合的互信息（Top-10 特征）...")
print(f"{'统计量组合':<15} {'互信息合计(bits)':<20} {'相对均值(倍)':<15} {'边际增量(bits)'}")
print("-" * 65)

prev_mi = 0
results = []
for name, stats in stats_combinations:
    feat_list = [compute_stat_for_dim(X_win_raw, d, stats) for d in top10_dims]
    X_combined = np.concatenate(feat_list, axis=1)  # (n_windows, 10*len(stats))

    mi = mutual_info_classif(X_combined, y_win, random_state=SEED)
    total_mi = np.nansum(mi)  # 处理可能的NaN
    marginal = total_mi - prev_mi
    ratio = total_mi / results[0][1] if results else 1.0

    print(f"{name:<15} {total_mi:<20.4f} {ratio:<15.2f} {marginal:<.4f}")
    results.append((name, total_mi, ratio, marginal))
    prev_mi = total_mi

print("\n实验完成。将上表中'互信息合计'列替换论文 Table 6，'边际增量'列可辅助分析。")