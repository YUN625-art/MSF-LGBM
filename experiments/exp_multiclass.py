"""
MSF-LGBM 多分类实验 —— CIC-IDS2017 15类攻击类型识别
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import skew
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix, recall_score
import glob, os, time, warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
TAU = 0.3
IDS2017_PATH = "data/CICIDS2017/"

def label_multi(label_str):
    s = str(label_str).strip().upper()
    mapping = {
        'BENIGN': 0,
        'DDOS': 1,
        'DOS HULK': 2,
        'DOS SLOWHTTPTEST': 3,
        'DOS SLOWLORIS': 4,
        'PORTSCAN': 5,
        'FTP-PATATOR': 6,
        'SSH-PATATOR': 7,
        'DOS GOLDENEYE': 8,
        'HEARTBLEED': 9,
        'WEB ATTACK - BRUTE FORCE': 10,
        'WEB ATTACK - SQL INJECTION': 11,
        'WEB ATTACK - XSS': 12,
        'BOT': 13,
        'INFILTRATION': 14
    }
    for key, val in mapping.items():
        if key in s:
            # 过滤掉样本太少的类（窗口化后<5个样本的合并为"其他"）
            return val
    # 未知类归为 BENIGN 但在多分类时合并为"其他"
    return 0

print("加载数据...")
files = sorted(glob.glob(os.path.join(IDS2017_PATH, "*.csv")))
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
print(f"原始数据: {len(df)} 行")

y_multi = df['Label'].apply(label_multi).values
unique, counts = np.unique(y_multi, return_counts=True)
print("类别分布:")
for u, c in zip(unique, counts):
    print(f"  class {u}: {c}")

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
print(f"数值特征: {X_raw.shape[1]} 维")

n = len(X_raw)
n_windows = n // WINDOW_SIZE
X_crop = X_raw[:n_windows * WINDOW_SIZE]
y_crop = y_multi[:n_windows * WINDOW_SIZE]
X_win = X_crop.reshape(n_windows, WINDOW_SIZE, -1)

y_2d = y_crop.reshape(n_windows, WINDOW_SIZE)
y_win_multi = np.array([np.argmax(np.bincount(y_2d[i])) for i in range(n_windows)])
print("窗口级类别分布:")
unique2, counts2 = np.unique(y_win_multi, return_counts=True)
for u, c in zip(unique2, counts2):
    print(f"  class {u}: {c}")

D = X_win.shape[-1]
skew_abs = np.array([np.abs(skew(X_win[:,:,d].flatten())) for d in range(D)])
high_skew_mask = skew_abs >= TAU
print(f"高偏度特征: {high_skew_mask.sum()}/{D}")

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

# 过滤掉样本太少的类（<10个窗口）
MIN_SAMPLES = 10
unique2, counts2 = np.unique(y_win_multi, return_counts=True)
valid_mask = np.isin(y_win_multi, unique2[counts2 >= MIN_SAMPLES])
X_feat_filtered = X_feat[valid_mask]
y_win_filtered = y_win_multi[valid_mask]
print(f"过滤后窗口数: {len(y_win_filtered)}, 类别数: {len(np.unique(y_win_filtered))}")

X_tr, X_t, y_tr, y_t = train_test_split(X_feat_filtered, y_win_filtered, test_size=0.2, random_state=SEED, stratify=y_win_filtered)
X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)
print(f"Train: {len(y_tr)}, Val: {len(y_va)}, Test: {len(y_te)}")

NUM_CLASSES = len(np.unique(y_tr))
print(f"分类数: {NUM_CLASSES}")

model = lgb.LGBMClassifier(
    n_estimators=300, max_depth=12, learning_rate=0.05,
    objective='multiclass', num_class=NUM_CLASSES,
    random_state=SEED, verbose=-1
)

t0 = time.time()
model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
          eval_metric='multi_logloss', callbacks=[lgb.early_stopping(10)])
train_time = time.time() - t0
print(f"训练耗时: {train_time:.1f}s")

y_pred = model.predict(X_te)
macro_f1 = f1_score(y_te, y_pred, average='macro')
weighted_f1 = f1_score(y_te, y_pred, average='weighted')

print(f"\nMacro-F1: {macro_f1:.4f}")
print(f"Weighted-F1: {weighted_f1:.4f}")
print(f"训练耗时: {train_time:.1f}s")

target_names = ['BENIGN', 'DDoS', 'DoS Hulk', 'DoS Slowhttptest', 'DoS Slowloris',
                'PortScan', 'FTP-Patator', 'SSH-Patator', 'DoS GoldenEye',
                'Heartbleed', 'Web-BruteForce', 'Web-SQL', 'Web-XSS', 'Bot', 'Infiltration']

print("\n分类报告:")
print(classification_report(y_te, y_pred, target_names=target_names[:NUM_CLASSES], digits=4))

recalls = recall_score(y_te, y_pred, average=None)
print("\n每类召回率:")
for name, rec in zip(target_names[:NUM_CLASSES], recalls):
    print(f"  {name}: {rec:.4f}")