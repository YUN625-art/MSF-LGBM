"""CNN-LSTM 实验：完整三数据集"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import time, glob, os, warnings
warnings.filterwarnings('ignore')

device = torch.device("cpu")
print(f"使用设备: {device}")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

WINDOW_SIZE = 30
MALICIOUS_THRESH = 0.1
BATCH_SIZE = 256
EPOCHS = 20
LR = 0.001

def label_binary(label):
    s = str(label).strip().upper()
    return 0 if ('BENIGN' in s or 'NORMAL' in s) else 1

def find_col(df, keywords):
    for c in df.columns:
        if all(k.lower() in c.lower().strip() for k in keywords):
            return c
    return None

def extract_basic_features(df):
    n = len(df)
    pc = find_col(df, ['protocol'])
    proto = pd.to_numeric(df[pc], errors='coerce').fillna(0).values if pc else np.full(n, 6)
    fc = find_col(df, ['total','fwd','packets'])
    bc = find_col(df, ['total','backward','packets'])
    pkts = (pd.to_numeric(df[fc], errors='coerce').fillna(0).values +
            pd.to_numeric(df[bc], errors='coerce').fillna(0).values if fc and bc else np.zeros(n))
    fl = find_col(df, ['total','length','fwd'])
    bl = find_col(df, ['total','length','bwd'])
    bys = (pd.to_numeric(df[fl], errors='coerce').fillna(0).values +
           pd.to_numeric(df[bl], errors='coerce').fillna(0).values if fl and bl else np.zeros(n))
    dc = find_col(df, ['flow','duration'])
    dur = pd.to_numeric(df[dc], errors='coerce').fillna(0).values if dc else np.zeros(n)
    sc = find_col(df, ['source','port'])
    sp = pd.to_numeric(df[sc], errors='coerce').fillna(0).values if sc else np.zeros(n)
    dpc = find_col(df, ['dest','port'])
    dp = pd.to_numeric(df[dpc], errors='coerce').fillna(0).values if dpc else np.zeros(n)
    return np.column_stack([proto, pkts, bys, dur, sp, dp]).astype(np.float32)

def load_all_windows_sequence(path, label_col, sample_size=None):
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    windows_X, windows_y = [], []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df['bl'] = df[label_col].apply(label_binary)
            Xb = extract_basic_features(df)
            for s in range(0, len(df)-WINDOW_SIZE+1, WINDOW_SIZE):
                windows_X.append(Xb[s:s+WINDOW_SIZE])
                r = df['bl'].values[s:s+WINDOW_SIZE].sum()/WINDOW_SIZE
                windows_y.append(1 if r>=MALICIOUS_THRESH else 0)
        except:
            pass
    X = np.array(windows_X, dtype=np.float32)
    y = np.array(windows_y, dtype=np.float32)
    if sample_size and len(y)>sample_size:
        idx = np.random.choice(len(y), sample_size, replace=False)
        X, y = X[idx], y[idx]
    print(f"  总窗口: {len(y)}, 恶意: {int(y.sum())}")
    return X, y

def load_unsw_sequence(path, sample_size=500000):
    dfs = [pd.read_csv(os.path.join(path, f"UNSW-NB15_{i}.csv"), header=None) for i in range(1,5)]
    df = pd.concat(dfs, ignore_index=True)
    y = df.iloc[:,-1].apply(lambda x: 1 if int(x)==1 else 0).values
    Xb = np.column_stack([
        pd.to_numeric(df.iloc[:,1], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,21], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,21], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,15], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,2], errors='coerce').fillna(0).values,
        pd.to_numeric(df.iloc[:,4], errors='coerce').fillna(0).values
    ]).astype(np.float32)
    if sample_size and len(y)>sample_size:
        idx = np.random.choice(len(y), sample_size, replace=False)
        Xb, y = Xb[idx], y[idx]
    windows_X, windows_y = [], []
    for s in range(0, len(y)-WINDOW_SIZE+1, WINDOW_SIZE):
        windows_X.append(Xb[s:s+WINDOW_SIZE])
        r = y[s:s+WINDOW_SIZE].sum()/WINDOW_SIZE
        windows_y.append(1 if r>=MALICIOUS_THRESH else 0)
    print(f"  总窗口: {len(windows_y)}, 恶意: {int(sum(windows_y))}")
    return np.array(windows_X, dtype=np.float32), np.array(windows_y, dtype=np.float32)

class CNNLSTM(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.lstm = nn.LSTM(64, hidden_dim, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.fc2 = nn.Linear(32, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = x.permute(0, 2, 1)
        _, (h, _) = self.lstm(x)
        x = h[-1]
        x = self.drop(torch.relu(self.fc1(x)))
        return self.fc2(x).squeeze(1)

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
        print(f"    Epoch {epoch+1}/{epochs}, Val F1: {val_f1:.4f}")
    return best_val_f1

def run_experiment(name, X, y):
    print(f"\n--- {name} ---")
    X_tr, X_t, y_tr, y_t = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_t, y_t, test_size=0.5, random_state=SEED, stratify=y_t)
    print(f"  Train: {len(y_tr)}, Val: {len(y_va)}, Test: {len(y_te)}")

    n_tr, seq, dim = X_tr.shape
    scaler = StandardScaler()
    X_tr_flat = scaler.fit_transform(X_tr.reshape(-1, dim)).reshape(n_tr, seq, dim)
    X_va_flat = scaler.transform(X_va.reshape(-1, dim)).reshape(len(X_va), seq, dim)
    X_te_flat = scaler.transform(X_te.reshape(-1, dim)).reshape(len(X_te), seq, dim)

    train_loader = DataLoader(TensorDataset(torch.tensor(X_tr_flat), torch.tensor(y_tr, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_va_flat), torch.tensor(y_va, dtype=torch.float32)), batch_size=BATCH_SIZE*2)
    test_loader = DataLoader(TensorDataset(torch.tensor(X_te_flat), torch.tensor(y_te, dtype=torch.float32)), batch_size=BATCH_SIZE*2)

    model = CNNLSTM(input_dim=dim).to(device)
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
    print(f"  Best Val F1: {best_val_f1:.4f}, Test F1: {test_f1:.4f}, Acc: {test_acc:.4f}, Prec: {test_prec:.4f}, Rec: {test_rec:.4f}")
    print(f"  训练耗时: {train_time:.1f}s")
    return (test_f1, test_acc, test_prec, test_rec, train_time)

print("=" * 60)
print("CNN-LSTM 实验")
print("=" * 60)

print("\n[1/3] CIC-IDS2017...")
X17, y17 = load_all_windows_sequence("data/CICIDS2017/", ' Label', sample_size=20000)
print("[2/3] CSE-CIC-IDS2018...")
X18, y18 = load_all_windows_sequence("data/CICIDS2018/", 'Label', sample_size=20000)
print("[3/3] UNSW-NB15...")
Xun, yun = load_unsw_sequence("data/NUSW-NB15/", sample_size=20000)

datasets = {
    "CIC-IDS2017": (X17, y17),
    "CSE-CIC-IDS2018": (X18, y18),
    "UNSW-NB15": (Xun, yun)
}
results = {}

for name, (X, y) in datasets.items():
    results[name] = run_experiment(name, X, y)

print("\n" + "=" * 60)
print("CNN-LSTM 结果汇总")
print("=" * 60)
print(f"{'数据集':<22} {'F1':<8} {'Acc':<8} {'Prec':<8} {'Recall':<8} {'Time':<8}")
for name, (f1, acc, prec, rec, t) in results.items():
    print(f"{name:<22} {f1:<8.4f} {acc:<8.4f} {prec:<8.4f} {rec:<8.4f} {t:<8.0f}s")
print("\nCNN-LSTM实验完成。")