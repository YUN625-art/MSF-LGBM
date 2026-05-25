"""
P2-2: SHAP 交互分析 - CIC-IDS2017 MSF-LGBM
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from scipy.stats import skew
from sklearn.model_selection import train_test_split
import glob, warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
TAU = 0.3
IDS2017_PATH = "data/CICIDS2017/"

# ==================== 数据加载与特征构建 ====================
print("加载数据...")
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
df.columns = [col.strip() for col in df.columns]

def label_binary(s):
    s = str(s).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

y = df['Label'].apply(label_binary).values

exclude = {'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
           'Source IP', 'Destination IP', 'SimillarHTTP',
           'Fwd Header Length', 'Bwd Header Length', 'Label'}
num_cols = []
for col in df.columns:
    if col in exclude:
        continue
    converted = pd.to_numeric(df[col], errors='coerce')
    if converted.notna().sum() / len(df) > 0.8:
        num_cols.append(col)

X_raw = np.zeros((len(df), len(num_cols)), dtype=np.float32)
for i, col in enumerate(num_cols):
    X_raw[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
print(f"原始数据: {X_raw.shape[0]} 行, {X_raw.shape[1]} 维特征")

# 窗口化
n = len(X_raw)
n_windows = n // WINDOW_SIZE
X_crop = X_raw[:n_windows * WINDOW_SIZE]
y_crop = y[:n_windows * WINDOW_SIZE]
X_win = X_crop.reshape(n_windows, WINDOW_SIZE, -1)
y_win = np.array([1 if y_crop[i*WINDOW_SIZE:(i+1)*WINDOW_SIZE].sum()/WINDOW_SIZE >= MALICIOUS_THRESH else 0
                   for i in range(n_windows)])

# 偏度掩码
high_skew_mask = np.array([np.abs(skew(X_win[:,:,d].flatten())) >= TAU for d in range(X_win.shape[-1])])
print(f"高偏度特征: {high_skew_mask.sum()}/{X_win.shape[-1]}")

def build_feat(X_w, mask):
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
        f.append(np.mean(z**3, axis=1))
        f.append(np.mean(z**4, axis=1) - 3)
    return np.concatenate(f, axis=1).astype(np.float32)

print("构建特征...")
X_feat = build_feat(X_win, high_skew_mask)
print(f"特征维度: {X_feat.shape[1]}")

# 生成特征名
base_stats = ['mean', 'std', 'max', 'min', 'p25', 'p50', 'p75', 'range', 'cv']
feat_names = []
for d in range(X_win.shape[-1]):
    for s in base_stats:
        feat_names.append(f"{num_cols[d]}_{s}")
    if high_skew_mask[d]:
        feat_names.append(f"{num_cols[d]}_skew")
        feat_names.append(f"{num_cols[d]}_kurt")

# 划分
X_tr, X_te, y_tr, y_te = train_test_split(X_feat, y_win, test_size=0.2, random_state=SEED, stratify=y_win)
print(f"Train: {len(y_tr)}, Test: {len(y_te)}")

# 训练模型
print("训练 LightGBM...")
model = lgb.LGBMClassifier(n_estimators=200, max_depth=10, learning_rate=0.05, random_state=SEED, verbose=-1)
model.fit(X_tr, y_tr)

# ==================== SHAP 分析 ====================
print("\n计算 SHAP 值...")
explainer = shap.TreeExplainer(model)
shap_vals = explainer.shap_values(X_te)
# shap_values 可能返回 (2, n_samples, n_features) 或 (n_samples, n_features) 对于 binary
if isinstance(shap_vals, list):
    shap_mal = shap_vals[1]  # 恶意类
else:
    shap_mal = shap_vals

print(f"SHAP 值形状: {shap_mal.shape}")

# 特征重要性
mean_abs_shap = np.abs(shap_mal).mean(axis=0)
top10_idx = np.argsort(-mean_abs_shap)[:10]

print("\nSHAP 重要性 Top 10 特征：")
for rank, idx in enumerate(top10_idx, 1):
    name = feat_names[idx] if idx < len(feat_names) else f"feat_{idx}"
    print(f"  {rank}. {name}: {mean_abs_shap[idx]:.6f}")

# SHAP 交互
n_samples = min(500, X_te.shape[0])
sample_idx = np.random.choice(X_te.shape[0], n_samples, replace=False)
X_sample = X_te[sample_idx]

print(f"\n计算 SHAP 交互矩阵（{n_samples} 个样本）...")
shap_inter = explainer.shap_interaction_values(X_sample)
print(f"交互矩阵形状: {shap_inter.shape}")

mean_inter = np.abs(shap_inter).mean(axis=0)
np.fill_diagonal(mean_inter, 0)

flat_idx = np.argsort(-mean_inter.flatten())
top_pairs = []
seen = set()
for idx in flat_idx:
    i, j = idx // mean_inter.shape[0], idx % mean_inter.shape[0]
    if i < j and (i, j) not in seen:
        top_pairs.append((i, j, mean_inter[i, j]))
        seen.add((i, j))
    if len(top_pairs) >= 5:
        break

print("\nSHAP 交互效应 Top 5 特征对：")
for rank, (i, j, val) in enumerate(top_pairs, 1):
    name_i = feat_names[i] if i < len(feat_names) else f"feat_{i}"
    name_j = feat_names[j] if j < len(feat_names) else f"feat_{j}"
    print(f"  {rank}. ({name_i}, {name_j}): {val:.6f}")

print("\n实验完成。")