"""
噪声鲁棒性验证 —— MSF-LGBM vs TSFresh+LightGBM
CIC-IDS2017, 10%窗口采样, 3次平均
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import skew
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.feature_selection import SelectKBest, f_classif
import glob, warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

IDS2017_PATH = 'data/CICIDS2017/'
WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
TAU = 0.3
DIM_CAP = 500
N_RUNS = 3

print('Loading CIC-IDS2017...')
files = sorted(glob.glob(IDS2017_PATH + '*.csv'))
df_list = []
for f in files:
    for enc in ['utf-8', 'latin-1']:
        try:
            df_list.append(pd.read_csv(f, low_memory=False, encoding=enc)); break
        except: continue
df = pd.concat(df_list, ignore_index=True)
df.columns = [c.strip() for c in df.columns]
print(f'  Flows: {len(df)}')

def label_binary(s):
    return 0 if 'BENIGN' in str(s).strip().upper() else 1
y = df['Label'].apply(label_binary).values

exclude = {'Flow ID','Src IP','Dst IP','Timestamp','Source IP','Destination IP',
           'SimillarHTTP','Fwd Header Length','Bwd Header Length','Label'}
num_cols = []
for col in df.columns:
    if col in exclude: continue
    if pd.to_numeric(df[col], errors='coerce').notna().sum()/len(df) > 0.8:
        num_cols.append(col)
X = np.zeros((len(df), len(num_cols)), dtype=np.float32)
for i,col in enumerate(num_cols):
    X[:,i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
print(f'  Features: {X.shape[1]}')

# Windowize
n = len(X)
n_windows = n // WINDOW_SIZE
X_crop = X[:n_windows*WINDOW_SIZE]
y_crop = y[:n_windows*WINDOW_SIZE]
X_win = X_crop.reshape(n_windows, WINDOW_SIZE, -1)
y_win = np.array([1 if y_crop[i*WINDOW_SIZE:(i+1)*WINDOW_SIZE].sum()/WINDOW_SIZE>=MALICIOUS_THRESH else 0
                  for i in range(n_windows)])
print(f'  Windows: {n_windows}, mal={y_win.mean():.3f}')

# 10% stratified sample
_, X_win_samp, _, y_win_samp = train_test_split(
    X_win, y_win, test_size=0.10, random_state=SEED, stratify=y_win
)
print(f'  Sampled: {len(y_win_samp)}, mal={y_win_samp.mean():.3f}')

# Build MSF features
print('Building MSF features...')
skew_abs = np.array([np.abs(skew(X_win_samp[:,:,d].flatten())) for d in range(X_win_samp.shape[-1])])
high_skew_mask = skew_abs >= TAU

def build_msf(X_w, mask):
    n,N,D = X_w.shape
    m=np.mean(X_w,axis=1);s=np.std(X_w,axis=1,ddof=1)
    mx=np.max(X_w,axis=1);mn=np.min(X_w,axis=1)
    p25=np.percentile(X_w,25,axis=1);p50=np.percentile(X_w,50,axis=1);p75=np.percentile(X_w,75,axis=1)
    rng=mx-mn;cv=s/(np.abs(m)+1e-9)
    feats=[m,s,mx,mn,p25,p50,p75,rng,cv]
    if np.any(mask):
        Xh=X_w[:,:,mask];mh=m[:,mask];sh=s[:,mask]+1e-9
        z=(Xh-mh[:,None,:])/sh[:,None,:]
        feats.append(np.mean(z**3,axis=1))
        feats.append(np.mean(z**4,axis=1)-3)
    return np.concatenate(feats,axis=1).astype(np.float32)

X_msf = build_msf(X_win_samp, high_skew_mask)
print(f'  MSF dim: {X_msf.shape[1]}')

# Build TSFresh features
print('Building TSFresh features...')
try:
    from tsfresh import extract_features
    from tsfresh.feature_extraction import MinimalFCParameters
    n, seq, d = X_win_samp.shape
    df_f = pd.DataFrame(X_win_samp.reshape(-1,d), columns=[f'f{i}' for i in range(d)])
    df_f['id'] = np.repeat(np.arange(n), seq)
    df_f['time'] = np.tile(np.arange(seq), n)
    X_tsf = extract_features(df_f, column_id='id', column_sort='time',
                          default_fc_parameters=MinimalFCParameters(),
                          disable_progressbar=True, n_jobs=1).fillna(0).values.astype(np.float32)
    print(f'  TSFresh dim: {X_tsf.shape[1]}')
except Exception as e:
    print(f'  TSFresh failed: {e}, using flatten')
    X_tsf = X_win_samp.reshape(X_win_samp.shape[0], -1)

# Noise function
def add_noise(X, noise_level=0.05):
    X_noisy = X.copy()
    stds = np.std(X, axis=0) + 1e-9
    X_noisy += np.random.normal(0, noise_level * stds, X.shape)
    return X_noisy

# Evaluation
print()
print('Noise Robustness Results:')
print('%-12s %-8s %-10s' % ('Method', 'Noise', 'F1 (3-run avg)'))
print('-'*35)

results = []
for method, X_feat, dim_cap in [
    ('TSFresh', X_tsf, DIM_CAP),
    ('MSF-LGBM', X_msf, None)
]:
    for noise in [0, 0.05]:
        X_use = add_noise(X_feat, noise) if noise > 0 else X_feat
        f1s = []
        for run in range(N_RUNS):
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_use, y_win_samp, test_size=0.2,
                random_state=SEED+run, stratify=y_win_samp
            )
            if dim_cap and X_tr.shape[1] > dim_cap:
                sel = SelectKBest(f_classif, k=dim_cap)
                X_tr = sel.fit_transform(X_tr, y_tr)
                X_te = sel.transform(X_te)
            model = lgb.LGBMClassifier(
                n_estimators=200, max_depth=10, learning_rate=0.05,
                random_state=SEED, verbose=-1
            )
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)
            f1s.append(f1_score(y_te, y_pred))
        mean_f1 = np.mean(f1s)
        std_f1 = np.std(f1s)
        results.append((method, noise, mean_f1, std_f1))
        print('%-12s %-8.0f %-10.4f (%.4f)' % (method, noise*100, mean_f1, std_f1))

# Summary
print()
print('Summary:')
for method in ['TSFresh', 'MSF-LGBM']:
    r0 = next(r for r in results if r[0]==method and r[1]==0)
    r5 = next(r for r in results if r[0]==method and r[1]==0.05)
    decay = (r0[2] - r5[2]) * 100
    print(f'  {method}: F1 decay with 5% noise = {decay:.2f}pp ({r0[2]:.4f} -> {r5[2]:.4f})')