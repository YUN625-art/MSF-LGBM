"""
零日攻击误分类模式分析 —— 评估模型对未知攻击的行为
协议：每次留一类攻击作为未知，训练 BENIGN vs 其他攻击 的二分类器，
      观察未知攻击被分到哪一边，以及与哪些已知攻击的统计特征最近
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import skew
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
import glob, os, warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

IDS2017_PATH = "data/CICIDS2017/"
WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
TAU = 0.3

# ==================== 数据加载 ====================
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

def label_attack_type(s):
    s = str(s).strip().upper()
    mapping = {'DDOS':1,'DOS HULK':2,'DOS SLOWHTTPTEST':3,'DOS SLOWLORIS':4,'PORTSCAN':5}
    for k,v in mapping.items():
        if k in s: return v
    return 0

y_attack = df['Label'].apply(label_attack_type).values

exclude = {'Flow ID','Src IP','Dst IP','Timestamp',
           'Source IP','Destination IP','SimillarHTTP',
           'Fwd Header Length','Bwd Header Length','Label'}
num_cols = []
for col in df.columns:
    if col in exclude: continue
    if pd.to_numeric(df[col], errors='coerce').notna().sum()/len(df)>0.8:
        num_cols.append(col)
X_raw = np.zeros((len(df), len(num_cols)), dtype=np.float32)
for i,col in enumerate(num_cols):
    X_raw[:,i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

n = len(X_raw)
n_windows = n // WINDOW_SIZE
X_crop = X_raw[:n_windows*WINDOW_SIZE]
y_crop = y_attack[:n_windows*WINDOW_SIZE]
X_win = X_crop.reshape(n_windows, WINDOW_SIZE, -1)
y_att_2d = y_crop.reshape(n_windows, WINDOW_SIZE)
y_win_attack = np.array([np.argmax(np.bincount(y_att_2d[i][y_att_2d[i]>0]))
                         if np.any(y_att_2d[i]>0) else 0
                         for i in range(n_windows)])

D = X_win.shape[-1]
skew_abs = np.array([np.abs(skew(X_win[:,:,d].flatten())) for d in range(D)])
high_skew_mask = skew_abs >= TAU

def build_feat(X_w, mask):
    n,N,D = X_w.shape
    mean_v = np.mean(X_w, axis=1)
    std_v = np.std(X_w, axis=1, ddof=1)
    max_v = np.max(X_w, axis=1); min_v = np.min(X_w, axis=1)
    p25_v = np.percentile(X_w, 25, axis=1)
    p50_v = np.percentile(X_w, 50, axis=1)
    p75_v = np.percentile(X_w, 75, axis=1)
    range_v = max_v - min_v
    cv_v = std_v/(mean_v+1e-9)
    f = [mean_v, std_v, max_v, min_v, p25_v, p50_v, p75_v, range_v, cv_v]
    if np.any(mask):
        Xh = X_w[:,:,mask]
        mh = mean_v[:,mask]; sh = std_v[:,mask]+1e-9
        z = (Xh - mh[:,None,:])/sh[:,None,:]
        f.append(np.mean(z**3, axis=1))
        f.append(np.mean(z**4, axis=1)-3)
    return np.concatenate(f, axis=1).astype(np.float32)

print("构建特征...")
X_feat = build_feat(X_win, high_skew_mask)
print(f"特征维度: {X_feat.shape[1]}")
y = y_win_attack

# ==================== 误分类模式分析 ====================
def analyze_unknown_misclassification(unknown_class):
    """
    排除 unknown_class，训练 BENIGN vs 其他攻击 的二分类器，
    分析未知攻击被模型判为什么
    """
    cls_name_map = {1:'DDoS',2:'DoS Hulk',3:'DoS Slowhttptest',4:'DoS Slowloris',5:'PortScan'}

    # 训练集：排除该攻击类型
    train_mask = (y != unknown_class)
    X_tr = X_feat[train_mask]
    y_tr = (y[train_mask] > 0).astype(int)  # BENIGN=0, 其他攻击=1

    # 测试集：只用被排除的攻击类型
    test_mask = (y == unknown_class)
    X_te = X_feat[test_mask]
    n_test = len(X_te)

    if n_test == 0:
        return None, None, 0, {}

    # 训练
    model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=10, learning_rate=0.05,
        random_state=SEED, verbose=-1
    )
    model.fit(X_tr, y_tr)

    # 预测未知攻击
    y_prob = model.predict_proba(X_te)[:, 1]  # 被判为"恶意"的概率
    y_pred = (y_prob > 0.5).astype(int)

    # 统计：未知攻击被判为正常 vs 恶意
    as_benign = (y_pred == 0).sum()
    as_malicious = (y_pred == 1).sum()
    pct_benign = 100 * as_benign / n_test
    pct_malicious = 100 * as_malicious / n_test

    # 平均概率（越高说明越像已知攻击）
    avg_prob = y_prob.mean()

    # 计算未知攻击与已知各类的质心距离
    centroids = {}
    for cls in sorted(np.unique(y[train_mask])):
        if cls == 0:
            centroids['BENIGN'] = X_feat[(y == 0)].mean(axis=0)
        else:
            centroids[cls_name_map[cls]] = X_feat[(y == cls)].mean(axis=0)

    unknown_centroid = X_te.mean(axis=0)
    distances = {}
    for name, cent in centroids.items():
        distances[name] = np.linalg.norm(unknown_centroid - cent)

    closest = min(distances, key=distances.get)

    return pct_benign, pct_malicious, avg_prob, closest, distances

# ==================== 实验 ====================
attack_classes = [1,2,3,4,5]
attack_names = ['DDoS','DoS Hulk','DoS Slowhttptest','DoS Slowloris','PortScan']

print("\n" + "=" * 70)
print("未知攻击误分类模式分析")
print("=" * 70)
print(f"{'未知攻击':<20} {'→判为正常':<14} {'→判为恶意':<14} {'平均恶意概率':<15} {'最近邻':<15}")
print("-" * 70)

results = []
for cls, name in zip(attack_classes, attack_names):
    pct_b, pct_m, avg_p, closest, dists = analyze_unknown_misclassification(cls)
    results.append((name, pct_b, pct_m, avg_p, closest, dists))
    print(f"{name:<20} {pct_b:<12.1f}% {pct_m:<12.1f}% {avg_p:<15.4f} {closest:<15}")

print("\n各攻击与未知类的欧氏距离矩阵：")
print(f"{'未知攻击':<20}", end="")
for name in ['BENIGN','DDoS','DoS Hulk','DoS Slowhttptest','DoS Slowloris','PortScan']:
    print(f"{name:<15}", end="")
print()
print("-" * 110)
for r in results:
    name, _, _, _, _, dists = r
    print(f"{name:<20}", end="")
    for cls_name in ['BENIGN','DDoS','DoS Hulk','DoS Slowhttptest','DoS Slowloris','PortScan']:
        print(f"{dists.get(cls_name, 0):<15.2f}", end="")
    print()

print("\n分析完成。")
