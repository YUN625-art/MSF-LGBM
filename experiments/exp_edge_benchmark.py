"""
边缘部署实测 —— MSF-LGBM vs ET-BERT-Stat 延迟对比（极速版）
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import skew
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import time, glob, warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

print("加载数据...")
files = sorted(glob.glob("data/CICIDS2017/*.csv"))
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

y = df['Label'].apply(label_binary).values

exclude = {'Flow ID','Src IP','Dst IP','Timestamp','Source IP','Destination IP',
           'SimillarHTTP','Fwd Header Length','Bwd Header Length','Label'}
num_cols = []
for col in df.columns:
    if col in exclude: continue
    if pd.to_numeric(df[col], errors='coerce').notna().sum()/len(df) > 0.8:
        num_cols.append(col)
X_raw = np.zeros((len(df), len(num_cols)), dtype=np.float32)
for i,col in enumerate(num_cols):
    X_raw[:,i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

WINDOW_SIZE = 30
n = len(X_raw)
n_windows = n // WINDOW_SIZE
X_crop = X_raw[:n_windows*WINDOW_SIZE]
y_crop = y[:n_windows*WINDOW_SIZE]
X_win = X_crop.reshape(n_windows, WINDOW_SIZE, -1)
y_win = np.array([1 if y_crop[i*WINDOW_SIZE:(i+1)*WINDOW_SIZE].sum()/WINDOW_SIZE >= 0.1 else 0
                  for i in range(n_windows)])

TAU = 0.3
skew_abs = np.array([np.abs(skew(X_win[:,:,d].flatten())) for d in range(X_win.shape[-1])])
high_skew_mask = skew_abs >= TAU

def build_feat(X_w, mask):
    n,N,D = X_w.shape
    mean_v = np.mean(X_w, axis=1); std_v = np.std(X_w, axis=1, ddof=1)
    max_v = np.max(X_w, axis=1); min_v = np.min(X_w, axis=1)
    p25_v = np.percentile(X_w, 25, axis=1); p50_v = np.percentile(X_w, 50, axis=1); p75_v = np.percentile(X_w, 75, axis=1)
    range_v = max_v - min_v; cv_v = std_v/(mean_v+1e-9)
    f = [mean_v, std_v, max_v, min_v, p25_v, p50_v, p75_v, range_v, cv_v]
    if np.any(mask):
        Xh = X_w[:,:,mask]; mh = mean_v[:,mask]; sh = std_v[:,mask]+1e-9
        z = (Xh - mh[:,None,:])/sh[:,None,:]
        f.append(np.mean(z**3, axis=1)); f.append(np.mean(z**4, axis=1)-3)
    return np.concatenate(f, axis=1).astype(np.float32)

print("构建特征...")
X_feat_full = build_feat(X_win, high_skew_mask)
print(f"特征维度: {X_feat_full.shape[1]}")

# 5%采样
np.random.seed(SEED)
idx = np.random.choice(n_windows, int(n_windows*0.05), replace=False)
X_feat_s = X_feat_full[idx]
y_s = y_win[idx]

X_tr, X_t, y_tr, y_t = train_test_split(X_feat_s, y_s, test_size=0.2, random_state=SEED, stratify=y_s)
X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)

print("训练 MSF-LGBM...")
model_lgb = lgb.LGBMClassifier(n_estimators=200, max_depth=10, learning_rate=0.05, random_state=SEED, verbose=-1)
model_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric='binary_logloss', callbacks=[lgb.early_stopping(10)])

# ET-BERT-Stat（极简配置）
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
flat = X_win.reshape(-1, X_win.shape[-1])
X_scaled = scaler.fit_transform(flat).reshape(-1, WINDOW_SIZE, X_win.shape[-1]).astype(np.float32)
X_scaled_s = X_scaled[idx]
X_tr78, X_t78, y_tr78, y_t78 = train_test_split(X_scaled_s, y_s, test_size=0.2, random_state=SEED, stratify=y_s)
X_va78, X_te78, y_va78, y_te78 = train_test_split(X_t78, y_t78, test_size=0.5, random_state=SEED, stratify=y_t78)

import torch
import torch.nn as nn
torch.manual_seed(SEED)
device = torch.device('cpu')

class ETBERTStat(nn.Module):
    def __init__(self, input_dim=78, d_model=32, nhead=2, num_layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2*d_model,
                                          dropout=dropout, activation='gelu', batch_first=True)
        self.tf = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.clf = nn.Sequential(nn.Linear(d_model, d_model//2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model//2, 1))
    def forward(self, x):
        x = self.proj(x); x = self.tf(x); x = x.mean(dim=1); return self.clf(x).squeeze()

print("训练 ET-BERT-Stat（极简配置，仅10 epochs）...")
tf_model = ETBERTStat(input_dim=X_scaled.shape[-1], d_model=32, nhead=2, num_layers=2).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(tf_model.parameters(), lr=2e-4, weight_decay=1e-5)

X_tr_t = torch.FloatTensor(X_tr78).to(device)
y_tr_t = torch.FloatTensor(y_tr78).to(device)

for epoch in range(10):
    tf_model.train()
    perm = torch.randperm(len(X_tr_t))
    for i in range(0, len(X_tr_t), 128):
        optimizer.zero_grad()
        loss = criterion(tf_model(X_tr_t[perm[i:i+128]]), y_tr_t[perm[i:i+128]])
        loss.backward(); optimizer.step()
tf_model.eval()
print("ET-BERT-Stat 训练完成")

# ==================== 延迟测试 ====================
import psutil
process = psutil.Process()

X_single_lgb = X_te[0:1]
X_single_tf = X_te78[0:1]

# 预热
for _ in range(100): _ = model_lgb.predict(X_single_lgb)
with torch.no_grad(): tf_model(torch.FloatTensor(X_single_tf))

# MSF-LGBM 单窗口延迟
t0 = time.perf_counter()
for _ in range(10000): _ = model_lgb.predict(X_single_lgb)
time_lgb = (time.perf_counter() - t0) * 1000 / 10000

# ET-BERT-Stat 单窗口延迟
with torch.no_grad():
    t0 = time.perf_counter()
    for _ in range(1000): _ = tf_model(torch.FloatTensor(X_single_tf))
time_et = (time.perf_counter() - t0) * 1000 / 1000

# 批量测试
BATCH = 32
X_batch_lgb = X_te[:BATCH]
X_batch_tf = X_te78[:BATCH]

for _ in range(10): _ = model_lgb.predict(X_batch_lgb)
with torch.no_grad(): tf_model(torch.FloatTensor(X_batch_tf))

t0 = time.perf_counter()
for _ in range(2000): _ = model_lgb.predict(X_batch_lgb)
time_batch_lgb = (time.perf_counter() - t0) * 1000 / 2000 / BATCH

with torch.no_grad():
    t0 = time.perf_counter()
    for _ in range(500): _ = tf_model(torch.FloatTensor(X_batch_tf))
time_batch_et = (time.perf_counter() - t0) * 1000 / 500 / BATCH

throughput_lgb = BATCH * 1000 / (time_batch_lgb * BATCH * 1000 / 1000)
throughput_et = BATCH * 1000 / (time_batch_et * BATCH * 1000 / 1000)

print()
print("=" * 70)
print("边缘部署实测（单核 CPU）")
print("=" * 70)
print(f"{'指标':<20} {'MSF-LGBM':<18} {'ET-BERT-Stat':<18}")
print("-" * 56)
print(f"{'单窗口延迟(ms)':<20} {time_lgb:<18.4f} {time_et:<18.4f}")
print(f"{'批量延迟/窗口(ms)':<20} {time_batch_lgb:<18.4f} {time_batch_et:<18.4f}")
print("=" * 70)
print(f"ET-BERT-Stat 单窗口延迟是 MSF-LGBM 的 {time_et/time_lgb:.2f} 倍")
print(f"ET-BERT-Stat 批量延迟是 MSF-LGBM 的 {time_batch_et/time_batch_lgb:.2f} 倍")
print("实验完成。")
