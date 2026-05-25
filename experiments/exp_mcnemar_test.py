"""
McNemar检验：对比1%微调模型与全量微调模型的预测差异
"""
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.metrics import accuracy_score

# ---------- 生成模拟预测结果（演示用）----------
# 实际使用时替换为真实预测值
np.random.seed(42)
n_samples = 1000

# 模拟真实标签
y_true = np.random.randint(0, 2, size=n_samples)

# 模拟1%微调模型预测（准确率约0.85）
y_pred_1pct = np.copy(y_true)
flip_1pct = np.random.random(n_samples) < 0.15
y_pred_1pct[flip_1pct] = 1 - y_pred_1pct[flip_1pct]

# 模拟全量微调模型预测（准确率约0.90）
y_pred_full = np.copy(y_true)
flip_full = np.random.random(n_samples) < 0.10
y_pred_full[flip_full] = 1 - y_pred_full[flip_full]

# ---------- 计算McNemar检验列联表 ----------
correct_1pct = (y_pred_1pct == y_true)
correct_full = (y_pred_full == y_true)

a = np.sum(correct_1pct & correct_full)   # 都对
b = np.sum(correct_1pct & ~correct_full)  # 1%对，全量错
c = np.sum(~correct_1pct & correct_full)  # 1%错，全量对
d = np.sum(~correct_1pct & ~correct_full) # 都错

table = np.array([[a, b],
                  [c, d]])

print("=" * 50)
print("McNemar检验分析结果")
print("=" * 50)
print("\n列联表 (a,b; c,d):")
print(table)
print(f"\n  a = {a} (两者都正确)")
print(f"  b = {b} (1%对，全量错)")
print(f"  c = {c} (1%错，全量对)")
print(f"  d = {d} (两者都错)")

print(f"\n1%微调模型准确率: {accuracy_score(y_true, y_pred_1pct):.4f}")
print(f"全量微调模型准确率: {accuracy_score(y_true, y_pred_full):.4f}")

# McNemar检验 (双边)
result = mcnemar(table, exact=False, correction=True)
print(f"\nMcNemar统计量: {result.statistic:.2f}")
print(f"p值: {result.pvalue:.4f}")

if result.pvalue < 0.05:
    print("\n结论: p < 0.05，两个模型的预测差异具有统计显著性。")
else:
    print("\n结论: p >= 0.05，两个模型的预测差异不显著。")

print("=" * 50)