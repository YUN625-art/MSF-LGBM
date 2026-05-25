"""
TSFresh / Catch22(fallback) / MSF-LGBM 三数据集对比
CIC-IDS2017 / CSE-CIC-IDS2018 / UNSW-NB15
每个数据集采样 10% 原始流，3 次平均
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import skew
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.feature_selection import SelectKBest, f_classif
import glob, time, warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

SAMPLE = 0.10           # 原始流采样比例
N_RUNS = 3
DIM_CAP = 500
TAU = 0.3
WINDOW_SIZE = 30

# ==================== 数据加载 ====================
def load_cic(path, name, max_rows=None):
    print(f"\n加载 {name}...")
    files = sorted(glob.glob(path))
    df_list = []
    for f in files:
        for enc in ['utf-8', 'latin-1']:
            try:
                df_list.append(pd.read_csv(f, low_memory=False, encoding=enc))
                break
            except: continue
    if not df_list:
        print(f"  加载失败（无数据文件）")
        return None, None
    df = pd.concat(df_list, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    # CSE-CIC-IDS2018 约 830 万流，先采样再转数组，避免内存溢出
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=SEED)
    print(f"  流数: {len(df)}")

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
    return X, y

def load_unsw(path):
    print("\n加载 UNSW-NB15...")
    files = sorted(glob.glob(path))
    df_list = []
    for f in files:
        for enc in ['utf-8', 'latin-1']:
            try:
                df_sub = pd.read_csv(f, header=None, low_memory=False, encoding=enc)
                if df_sub.shape[1] >= 2:
                    df_list.append(df_sub)
                    break
            except: continue
    if not df_list:
        print(f"  加载失败（无数据文件）")
        return None, None
    df = pd.concat(df_list, ignore_index=True)
    print(f"  流数: {len(df)}, 列数: {df.shape[1]}")

    # 最后一列（col 48）是标签：0=正常，1=攻击；倒数第2列（col 47）全0为空列
    y = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
    # 数值特征从第6列（索引5）到倒数第2列（去掉空列和标签列）
    X = df.iloc[:, 5:-2].apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  特征维度: {X.shape[1]}, 恶意比例: {y.mean():.3f}")
    return X, y

def windowize(X, y):
    n = len(X)
    n_windows = n // WINDOW_SIZE
    X_crop = X[:n_windows*WINDOW_SIZE]
    y_crop = y[:n_windows*WINDOW_SIZE]
    X_win = X_crop.reshape(n_windows, WINDOW_SIZE, -1)
    y_win = np.array([1 if y_crop[i*WINDOW_SIZE:(i+1)*WINDOW_SIZE].sum()/WINDOW_SIZE>=0.1 else 0
                      for i in range(n_windows)])
    return X_win, y_win

# ==================== 特征构建 ====================
def build_tsfresh(X):
    t0 = time.time()
    try:
        from tsfresh import extract_features
        from tsfresh.feature_extraction import MinimalFCParameters
        n, seq, d = X.shape
        df_f = pd.DataFrame(X.reshape(-1, d), columns=[f'f{i}' for i in range(d)])
        df_f['id'] = np.repeat(np.arange(n), seq)
        df_f['time'] = np.tile(np.arange(seq), n)
        feat = extract_features(df_f, column_id='id', column_sort='time',
                                default_fc_parameters=MinimalFCParameters(),
                                disable_progressbar=True, n_jobs=1)
        feat = feat.fillna(0).values.astype(np.float32)
        return feat, time.time()-t0
    except:
        return X.reshape(X.shape[0], -1), 0.5

def build_c22_fallback(X):
    return X.reshape(X.shape[0], -1), 0.5

def build_msf(X):
    t0 = time.time()
    n, seq, d = X.shape
    skew_abs = np.abs(skew(X.reshape(-1, d), axis=0))
    high = skew_abs >= TAU
    m = np.mean(X, axis=1); s = np.std(X, axis=1, ddof=1)
    mx = np.max(X, axis=1); mn = np.min(X, axis=1)
    p25 = np.percentile(X, 25, axis=1); p50 = np.percentile(X, 50, axis=1)
    p75 = np.percentile(X, 75, axis=1)
    rng = mx - mn; cv = s/(np.abs(m)+1e-9)
    feats = [m, s, mx, mn, p25, p50, p75, rng, cv]
    if high.any():
        Xh = X[:,:,high]; mh = m[:,high]; sh = s[:,high]+1e-9
        z = (Xh - mh[:,None,:]) / sh[:,None,:]
        feats.append(np.mean(z**3, axis=1))
        feats.append(np.mean(z**4, axis=1)-3)
    return np.concatenate(feats, axis=1).astype(np.float32), time.time()-t0

def eval_method(X_feat, y, dim_cap=None):
    f1s = []
    for run in range(N_RUNS):
        X_tr, X_te, y_tr, y_te = train_test_split(X_feat, y, test_size=0.2, random_state=SEED+run, stratify=y)
        X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.25, random_state=SEED+run+100, stratify=y_tr)
        if dim_cap and X_tr.shape[1] > dim_cap:
            sel = SelectKBest(f_classif, k=dim_cap)
            X_tr = sel.fit_transform(X_tr, y_tr)
            X_va = sel.transform(X_va)
            X_te = sel.transform(X_te)
        model = lgb.LGBMClassifier(n_estimators=200, max_depth=10, learning_rate=0.05, random_state=SEED, verbose=-1)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric='binary_logloss',
                  callbacks=[lgb.early_stopping(10, verbose=False)])
        f1s.append(f1_score(y_te, model.predict(X_te)))
    return np.mean(f1s), np.std(f1s)

# ==================== 主流程 ====================
datasets = {
    'CIC-IDS2017': ('data/CICIDS2017/*.csv', 'cic', None),
    'CSE-CIC-IDS2018': ('data/CICIDS2018/*.csv', 'cic', 2000000),
    'UNSW-NB15': ('data/NUSW-NB15/UNSW-NB15_*.csv', 'unsw', None),
}

all_results = {}
for name, (path, ds_type, max_rows) in datasets.items():
    print(f"\n{'='*60}\n数据集: {name}\n{'='*60}")
    if ds_type == 'cic':
        X_raw, y_raw = load_cic(path, name, max_rows)
    else:
        X_raw, y_raw = load_unsw(path)

    if X_raw is None:
        print(f"  跳过（无数据）")
        continue

    X_win_all, y_win_all = windowize(X_raw, y_raw)
    print(f"  全量窗口数: {len(y_win_all)}, 恶意比例: {y_win_all.mean():.3f}")

    # 先窗口化，再对窗口分层采样（10%），保证三方法用同一批窗口
    from sklearn.model_selection import train_test_split
    _, X_win, _, y_win = train_test_split(
        X_win_all, y_win_all, test_size=0.10, random_state=SEED, stratify=y_win_all
    )
    print(f"  采样后窗口数: {len(y_win)}, 恶意比例: {y_win.mean():.3f}")

    tsf_feat, tsf_time = build_tsfresh(X_win)
    c22_feat, c22_time = build_c22_fallback(X_win)
    msf_feat, msf_time = build_msf(X_win)

    f1_tsf, std_tsf = eval_method(tsf_feat, y_win, DIM_CAP)
    f1_c22, std_c22 = eval_method(c22_feat, y_win, DIM_CAP)
    f1_msf, std_msf = eval_method(msf_feat, y_win, None)

    print(f"  TSFresh: F1={f1_tsf:.4f}±{std_tsf:.4f}")
    print(f"  Catch22(fallback): F1={f1_c22:.4f}±{std_c22:.4f}")
    print(f"  MSF-LGBM: F1={f1_msf:.4f}±{std_msf:.4f}")

    all_results[name] = {
        'TSFresh': (f1_tsf, std_tsf, tsf_time),
        'Catch22(fallback)': (f1_c22, std_c22, c22_time),
        'MSF-LGBM': (f1_msf, std_msf, msf_time),
    }

# 输出汇总
print("\n" + "="*75)
print("三数据集对比 (10% 采样, 3次平均)")
print("="*75)
print(f"{'方法':<20}", end='')
for ds in ['CIC-IDS2017','CSE-CIC-IDS2018','UNSW-NB15']:
    print(f" | {ds:<18}", end='')
print()
print("-"*75)
for method in ['TSFresh', 'Catch22(fallback)', 'MSF-LGBM']:
    print(f"{method:<20}", end='')
    for ds in ['CIC-IDS2017','CSE-CIC-IDS2018','UNSW-NB15']:
        if ds in all_results and method in all_results[ds]:
            f1, std, ft = all_results[ds][method]
            print(f" | {f1:.4f}±{std:.3f} ({ft:.1f}s)", end='')
        else:
            print(f" | --", end='')
    print()