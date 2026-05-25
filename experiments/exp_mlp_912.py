"""
实验：MLP-912
输入：912维多粒度统计特征（与MSF-LGBM完全相同）
输出：二分类
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import time, glob, os, warnings
warnings.filterwarnings('ignore')

# -------------------- 配置 --------------------
try:
    import torch.xpu
    device = torch.device("xpu")
except Exception:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
try:
    import torch.xpu
    torch.xpu.manual_seed_all(SEED)
except Exception:
    pass

IDS2017_PATH = "data/CICIDS2017/"
IDS2018_PATH = "data/CICIDS2018/"
UNSW_PATH   = "data/NUSW-NB15/"
WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1

BATCH_SIZE = 128
EPOCHS = 100  # MLP需要更多epoch
LR = 1e-3
PATIENCE = 15  # 早停耐心值

# -------------------- 工具函数（与MSF-LGBM完全一致） --------------------
def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

def load_cic_csv(path, label_col, sample_size=None):
    """与msf_lgbm.py完全一致的数据加载"""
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
    y = df[label_col.strip()].apply(label_binary).values

    # 与MSF-LGBM相同的排除列和筛选逻辑
    exclude_cols = {'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
                    'Source IP', 'Destination IP', 'SimillarHTTP',
                    'Fwd Header Length', 'Bwd Header Length', label_col.strip()}

    numeric_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        converted = pd.to_numeric(df[col], errors='coerce')
        valid_ratio = converted.notna().sum() / len(df)
        if valid_ratio > 0.8:
            numeric_cols.append(col)

    if sample_size and len(df) > sample_size:
        idx = np.random.choice(len(df), sample_size, replace=False)
        df = df.iloc[idx].reset_index(drop=True)
        y = y[idx]

    X = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, col in enumerate(numeric_cols):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y, numeric_cols

def load_unsw_csv(path, sample_size=500000):
    """与msf_lgbm.py一致"""
    dfs = [pd.read_csv(os.path.join(path, f"UNSW-NB15_{i}.csv"), header=None) for i in range(1,5)]
    df = pd.concat(dfs, ignore_index=True)
    y = df.iloc[:, -1].apply(lambda x: 1 if int(x) == 1 else 0).values

    numeric_cols = []
    for i in range(df.shape[1] - 2):
        converted = pd.to_numeric(df.iloc[:, i], errors='coerce')
        valid_ratio = converted.notna().sum() / len(df)
        if valid_ratio > 0.8:
            numeric_cols.append(i)

    X = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, idx in enumerate(numeric_cols):
        X[:, i] = pd.to_numeric(df.iloc[:, idx], errors='coerce').fillna(0).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if sample_size and len(X) > sample_size:
        idx = np.random.choice(len(X), sample_size, replace=False)
        X, y = X[idx], y[idx]

    return X, y, [f"feat_{i}" for i in range(len(numeric_cols))]

# -------------------- 多粒度统计特征构建（与MSF-LGBM完全一致） --------------------
def compute_window_features(X, y, window_size=30):
    """
    与msf_lgbm.py完全一致的12种统计量计算
    """
    n_features = X.shape[1]
    n_windows = len(X) // window_size

    windows_X, windows_y = [], []

    for start in range(0, n_windows * window_size, window_size):
        win_X = X[start:start + window_size]
        win_y = y[start:start + window_size]

        mean_vals = np.mean(win_X, axis=0)
        std_vals = np.std(win_X, axis=0)
        max_vals = np.max(win_X, axis=0)
        min_vals = np.min(win_X, axis=0)
        p25_vals = np.percentile(win_X, 25, axis=0)
        p50_vals = np.percentile(win_X, 50, axis=0)
        p75_vals = np.percentile(win_X, 75, axis=0)

        skew_vals = np.zeros(n_features)
        kurt_vals = np.zeros(n_features)
        for j in range(n_features):
            col = win_X[:, j]
            m = np.mean(col)
            s = np.std(col)
            if s > 1e-9:
                skew_vals[j] = np.mean(((col - m) / s) ** 3)
                kurt_vals[j] = np.mean(((col - m) / s) ** 4) - 3

        range_vals = max_vals - min_vals
        cv_vals = std_vals / (mean_vals + 1e-9)

        win_feat = np.concatenate([
            mean_vals, std_vals, max_vals, min_vals,
            p25_vals, p50_vals, p75_vals,
            skew_vals, kurt_vals, range_vals,
            std_vals, cv_vals  # std_dev_vals = std_vals
        ])

        windows_X.append(win_feat)
        malicious_ratio = win_y.sum() / len(win_y)
        windows_y.append(1 if malicious_ratio >= MALICIOUS_THRESH else 0)

    return np.array(windows_X, dtype=np.float32), np.array(windows_y)

# -------------------- MLP模型 --------------------
class MLP912(nn.Module):
    def __init__(self, input_dim=912, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)

def train_model(model, train_loader, val_loader, epochs, optimizer, criterion, patience):
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    best_val_f1 = 0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()

        # 验证
        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                out = model(Xb.to(device))
                pred = (torch.sigmoid(out) > 0.5).float().cpu().numpy()
                preds.extend(pred)
                labels.extend(yb.numpy())
        val_f1 = f1_score(labels, preds, average='binary')

        scheduler.step(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = model.state_dict().copy()
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs}, Val F1: {val_f1:.4f}, Best: {best_val_f1:.4f}")

        if no_improve >= patience:
            print(f"    早停于 epoch {epoch+1}")
            break

    # 恢复最佳模型
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_val_f1

# -------------------- 主程序 --------------------
print("=" * 60)
print("实验：MLP-912（912维多粒度统计特征）")
print("=" * 60)

print("\n[1/3] 加载 CIC-IDS2017...")
X_17, y_17, cols_17 = load_cic_csv(IDS2017_PATH, ' Label')
print("[2/3] 加载 CSE-CIC-IDS2018...")
X_18, y_18, cols_18 = load_cic_csv(IDS2018_PATH, 'Label', sample_size=2000000)
print("[3/3] 加载 UNSW-NB15...")
X_unsw, y_unsw, cols_unsw = load_unsw_csv(UNSW_PATH)

# 构建多粒度统计特征（与MSF-LGBM完全一致）
print("\n构建多粒度统计特征...")
Xw_17, yw_17 = compute_window_features(X_17, y_17)
print(f"  CIC-IDS2017: {Xw_17.shape[0]} 窗口, {Xw_17.shape[1]} 维特征")
Xw_18, yw_18 = compute_window_features(X_18, y_18)
print(f"  CSE-CIC-IDS2018: {Xw_18.shape[0]} 窗口, {Xw_18.shape[1]} 维特征")
Xw_unsw, yw_unsw = compute_window_features(X_unsw, y_unsw)
print(f"  UNSW-NB15: {Xw_unsw.shape[0]} 窗口, {Xw_unsw.shape[1]} 维特征")

datasets = {
    "CIC-IDS2017": (Xw_17, yw_17),
    "CSE-CIC-IDS2018": (Xw_18, yw_18),
    "UNSW-NB15": (Xw_unsw, yw_unsw)
}
results = {}

for name, (X, y) in datasets.items():
    print(f"\n--- {name} ---")
    X_tr, X_t, y_tr, y_t = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)
    print(f"  Train: {len(y_tr)}, Val: {len(y_va)}, Test: {len(y_te)}")
    print(f"  训练集标签分布: 良性={(y_tr==0).sum()}, 恶性={(y_tr==1).sum()}")
    print(f"  特征范围: min={X_tr.min():.2f}, max={X_tr.max():.2f}")

    # StandardScaler标准化（MLP必需）
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_va = scaler.transform(X_va)
    X_te = scaler.transform(X_te)
    print(f"  标准化完成: min={X_tr.min():.2f}, max={X_tr.max():.2f}")

    # 计算类别权重（处理不平衡）
    classes = np.unique(y_tr)
    weights = compute_class_weight('balanced', classes=classes, y=y_tr)
    pos_weight = torch.tensor([weights[1] / weights[0]], dtype=torch.float32).to(device)
    print(f"  类别权重: pos_weight={pos_weight.item():.2f}")

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_va), torch.tensor(y_va, dtype=torch.float32)),
        batch_size=BATCH_SIZE * 2
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_te), torch.tensor(y_te, dtype=torch.float32)),
        batch_size=BATCH_SIZE * 2
    )

    model = MLP912(input_dim=X_tr.shape[1]).to(device)
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 带pos_weight的BCEWithLogitsLoss + 降低学习率 + 增加权重衰减
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-3)

    start = time.time()
    best_val_f1 = train_model(model, train_loader, val_loader, EPOCHS, optimizer, criterion, PATIENCE)
    train_time = time.time() - start

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for Xb, yb in test_loader:
            out = model(Xb.to(device))
            pred = (torch.sigmoid(out) > 0.5).float().cpu().numpy()
            preds.extend(pred)
            labels.extend(yb.numpy())
    test_f1 = f1_score(labels, preds, average='binary')
    test_acc = accuracy_score(labels, preds)
    test_prec = precision_score(labels, preds, average='binary')
    test_rec = recall_score(labels, preds, average='binary')
    results[name] = (test_f1, test_acc, test_prec, test_rec, train_time)
    print(f"  Best Val F1: {best_val_f1:.4f}, Test F1: {test_f1:.4f}, Acc: {test_acc:.4f}, Prec: {test_prec:.4f}, Rec: {test_rec:.4f}")
    print(f"  训练耗时: {train_time:.1f}s")

print("\n" + "=" * 60)
print("实验（MLP-912）结果汇总")
print("=" * 60)
print(f"{'数据集':<22} {'F1':<8} {'Acc':<8} {'Prec':<8} {'Recall':<8} {'Time':<8}")
for name, (f1, acc, prec, rec, t) in results.items():
    print(f"{name:<22} {f1:<8.4f} {acc:<8.4f} {prec:<8.4f} {rec:<8.4f} {t:<8.0f}s")
print("\n实验完成。")