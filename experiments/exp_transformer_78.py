"""
实验：Transformer-78 深度序列方法
输入：(batch, 30, 78) 序列，使用与MSF-LGBM相同的78维原始特征
输出：二分类
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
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
EPOCHS = 50
LR = 0.001

# -------------------- 工具函数 --------------------
def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

def find_col(df, keywords):
    for c in df.columns:
        if all(k.lower() in c.lower().strip() for k in keywords):
            return c
    return None

def extract_all_numeric_features(df, label_col=None):
    """
    与MSF-LGBM完全一致的特征提取逻辑
    - 使用与msf_lgbm.py相同的排除列集合
    - valid_ratio > 0.8 的数值列筛选
    - 无穷值处理：posinf=0.0, neginf=0.0
    """
    exclude_cols = {'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
                   'Source IP', 'Destination IP', 'SimillarHTTP',
                   'Fwd Header Length', 'Bwd Header Length'}
    if label_col:
        exclude_cols.add(label_col)

    numeric_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        converted = pd.to_numeric(df[col], errors='coerce')
        valid_ratio = converted.notna().sum() / len(df)
        if valid_ratio > 0.8:
            numeric_cols.append(col)

    # 与MSF-LGBM一致的逐列转换方式
    X = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, col in enumerate(numeric_cols):
        X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"  提取数值特征: {len(numeric_cols)} 维")
    return X

def load_all_windows_sequence_78d(path, label_col, sample_size=None):
    """加载78维原始特征序列（与MSF-LGBM一致的加载逻辑，统一列名）"""
    files = sorted(glob.glob(os.path.join(path, "*.csv")))

    # 第一遍：收集所有文件的列名，确定公共数值列
    all_numeric_cols = None
    for f in files:
        try:
            df_temp = pd.read_csv(f, low_memory=False, nrows=1000, encoding='utf-8')
        except:
            try:
                df_temp = pd.read_csv(f, low_memory=False, nrows=1000, encoding='latin-1')
            except:
                pass
        try:
            df_temp.columns = [col.strip() for col in df_temp.columns]
            exclude_cols = {'Flow ID', 'Src IP', 'Dst IP', 'Timestamp',
                           'Source IP', 'Destination IP', 'SimillarHTTP',
                           'Fwd Header Length', 'Bwd Header Length', label_col.strip()}
            file_numeric_cols = []
            for col in df_temp.columns:
                if col in exclude_cols:
                    continue
                converted = pd.to_numeric(df_temp[col], errors='coerce')
                if converted.notna().sum() / len(df_temp) > 0.8:
                    file_numeric_cols.append(col)
            if all_numeric_cols is None:
                all_numeric_cols = set(file_numeric_cols)
            else:
                all_numeric_cols = all_numeric_cols.intersection(set(file_numeric_cols))
            del df_temp
        except:
            pass

    # 取前77个公共列（确保顺序一致）
    common_cols = sorted(list(all_numeric_cols))[:77] if all_numeric_cols else []
    print(f"  公共数值特征: {len(common_cols)} 维")

    # 第二遍：真正加载数据
    windows_X, windows_y = [], []
    for f in files:
        try:
            df_temp = pd.read_csv(f, low_memory=False, encoding='utf-8')
        except:
            try:
                df_temp = pd.read_csv(f, low_memory=False, encoding='latin-1')
            except:
                pass
        try:
            df_temp.columns = [col.strip() for col in df_temp.columns]
            label_col_clean = label_col.strip()
            df_temp['bl'] = df_temp[label_col_clean].apply(label_binary)

            # 只提取公共列
            X_all = np.zeros((len(df_temp), len(common_cols)), dtype=np.float32)
            for i, col in enumerate(common_cols):
                X_all[:, i] = pd.to_numeric(df_temp[col], errors='coerce').fillna(0).values
            X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)

            n_windows = len(df_temp) // WINDOW_SIZE
            for start in range(0, n_windows * WINDOW_SIZE, WINDOW_SIZE):
                windows_X.append(X_all[start:start + WINDOW_SIZE])
                r = df_temp['bl'].values[start:start + WINDOW_SIZE].sum() / WINDOW_SIZE
                windows_y.append(1 if r >= MALICIOUS_THRESH else 0)
            del df_temp, X_all
        except Exception as e:
            print(f"  跳过文件 {f}: {e}")
            pass

    X = np.array(windows_X, dtype=np.float32)
    y = np.array(windows_y, dtype=np.float32)
    if sample_size and len(y) > sample_size:
        idx = np.random.choice(len(y), sample_size, replace=False)
        X, y = X[idx], y[idx]
    print(f"  总窗口: {len(y)}, 恶意: {int(y.sum())}, 特征维度: {X.shape[-1]}")
    return X, y

def load_unsw_sequence_78d(path, sample_size=500000):
    """UNSW-NB15加载78维特征（与MSF-LGBM一致）"""
    dfs = [pd.read_csv(os.path.join(path, f"UNSW-NB15_{i}.csv"), header=None) for i in range(1,5)]
    df = pd.concat(dfs, ignore_index=True)
    y = df.iloc[:, -1].apply(lambda x: 1 if int(x) == 1 else 0).values

    # 与MSF-LGBM一致的列筛选逻辑（前42列，排除最后两列）
    numeric_cols = []
    for i in range(df.shape[1] - 2):
        converted = pd.to_numeric(df.iloc[:, i], errors='coerce')
        valid_ratio = converted.notna().sum() / len(df)
        if valid_ratio > 0.8:
            numeric_cols.append(i)

    # 使用与CIC相同的逐列转换方式
    X_all = np.zeros((len(df), len(numeric_cols)), dtype=np.float32)
    for i, idx in enumerate(numeric_cols):
        X_all[:, i] = pd.to_numeric(df.iloc[:, idx], errors='coerce').fillna(0).values
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)

    if sample_size and len(y) > sample_size:
        idx = np.random.choice(len(y), sample_size, replace=False)
        X_all, y = X_all[idx], y[idx]

    n_windows = len(y) // WINDOW_SIZE
    windows_X, windows_y = [], []
    for start in range(0, n_windows * WINDOW_SIZE, WINDOW_SIZE):
        windows_X.append(X_all[start:start + WINDOW_SIZE])
        r = y[start:start + WINDOW_SIZE].sum() / WINDOW_SIZE
        windows_y.append(1 if r >= MALICIOUS_THRESH else 0)
    print(f"  总窗口: {len(windows_y)}, 恶意: {int(sum(windows_y))}, 特征维度: {windows_X[0].shape[-1]}")
    return np.array(windows_X, dtype=np.float32), np.array(windows_y, dtype=np.float32)

# -------------------- Transformer序列模型 --------------------
class TransformerSeq78(nn.Module):
    def __init__(self, input_dim=78, d_model=128, nhead=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, seq_len=30, feature_dim=78)
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x.mean(dim=1)   # 全局平均池化
        return self.fc(x).squeeze(1)

def train_model(model, train_loader, val_loader, epochs, lr):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val_f1 = 0
    for epoch in range(epochs):
        model.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                out = model(Xb.to(device))
                pred = (torch.sigmoid(out) > 0.5).float().cpu().numpy()
                preds.extend(pred)
                labels.extend(yb.numpy())
        val_f1 = f1_score(labels, preds, average='binary')
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
        if (epoch+1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs}, Val F1: {val_f1:.4f}")
    return best_val_f1

# -------------------- 主程序 --------------------
print("=" * 60)
print("实验：Transformer-78（78维原始特征序列）")
print("=" * 60)

print("\n[1/3] CIC-IDS2017...")
X17, y17 = load_all_windows_sequence_78d(IDS2017_PATH, ' Label')
print("[2/3] CSE-CIC-IDS2018...")
X18, y18 = load_all_windows_sequence_78d(IDS2018_PATH, 'Label', sample_size=200000)
print("[3/3] UNSW-NB15...")
Xun, yun = load_unsw_sequence_78d(UNSW_PATH)

datasets = {
    "CIC-IDS2017": (X17, y17),
    "CSE-CIC-IDS2018": (X18, y18),
    "UNSW-NB15": (Xun, yun)
}
results = {}

for name, (X, y) in datasets.items():
    print(f"\n--- {name} ---")
    X_tr, X_t, y_tr, y_t = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)
    print(f"  Train: {len(y_tr)}, Val: {len(y_va)}, Test: {len(y_te)}")

    n_tr, seq, dim = X_tr.shape
    # 不使用StandardScaler，直接使用原始值（与MSF-LGBM一致）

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

    model = TransformerSeq78(input_dim=dim).to(device)
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")
    start = time.time()
    best_val_f1 = train_model(model, train_loader, val_loader, EPOCHS, LR)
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
print("实验（Transformer-78）结果汇总")
print("=" * 60)
print(f"{'数据集':<22} {'F1':<8} {'Acc':<8} {'Prec':<8} {'Recall':<8} {'Time':<8}")
for name, (f1, acc, prec, rec, t) in results.items():
    print(f"{name:<22} {f1:<8.4f} {acc:<8.4f} {prec:<8.4f} {rec:<8.4f} {t:<8.0f}s")
print("\n实验完成。")