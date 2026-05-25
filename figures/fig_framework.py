"""
论文框架图：MSF-LGBM 双重自适应多粒度统计特征构建（精确坐标版）
输出：PDF矢量图 + 300 DPI PNG
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 9
plt.rcParams['savefig.dpi'] = 300

OUTDIR = 'paper/'

def draw_framework():
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis('off')

    # 颜色定义
    color_bg_stage1 = '#F0F4F8'
    color_bg_stage2 = '#F9F6F0'
    color_high = '#D4EDDA'
    color_low = '#FFF3CD'
    color_train = '#FFE5B4'
    color_compress = '#C9E4DE'
    color_output = '#F8D7DA'
    color_neutral = '#E9ECEF'
    arrow_color = '#4A4A4A'

    # ========== Stage 1 背景框 ==========
    stage1_box = mpatches.FancyBboxPatch((0.5, 2.6), 5.2, 3.6,
                                         boxstyle=mpatches.BoxStyle("Round", pad=0.1),
                                         facecolor=color_bg_stage1, edgecolor='#A0B0C0', linewidth=1.2, linestyle='--')
    ax.add_patch(stage1_box)
    ax.text(0.7, 5.9, "Stage 1: Prior Skewness Filtering (No training, cold start)",
            fontsize=10, fontweight='bold', color='#2C3E50')

    # 1. 输入窗口
    in_box = mpatches.FancyBboxPatch((1.0, 4.2), 1.8, 1.0,
                                     boxstyle=mpatches.BoxStyle("Round", pad=0.05),
                                     facecolor=color_neutral, edgecolor='black', linewidth=1)
    ax.add_patch(in_box)
    ax.text(1.9, 4.8, "Window Flow Matrix", ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(1.9, 4.5, "N = 30 flows, D ≈ 76", ha='center', va='center', fontsize=8)

    # 2. 菱形判断框（扩大尺寸，确保文字不溢出）
    # 菱形中心 (3.5, 4.7)，左右顶点 x=2.9 和 4.1，上下顶点 y=5.2 和 4.2
    diamond_verts = [(3.5, 5.3), (4.1, 4.7), (3.5, 4.1), (2.9, 4.7)]
    diamond = plt.Polygon(diamond_verts, facecolor='white', edgecolor='black', linewidth=1.2)
    ax.add_patch(diamond)
    ax.text(3.5, 4.85, "|Skewness| ≥ τ ?", ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(3.5, 4.55, "τ = 0.3", ha='center', va='center', fontsize=8)

    # 箭头：输入框右边缘中点到菱形左顶点
    ax.annotate('', xy=(2.9, 4.7), xytext=(2.8, 4.7),
                arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.5))

    # 3. 高偏度分支 (Yes)
    ax.annotate('', xy=(4.3, 5.2), xytext=(3.5, 5.3),
                arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.2))
    ax.text(3.9, 5.45, "Yes", fontsize=8, ha='center')
    high_box = mpatches.FancyBboxPatch((4.3, 4.9), 1.4, 0.7,
                                       boxstyle=mpatches.BoxStyle("Round", pad=0.03),
                                       facecolor=color_high, edgecolor='black')
    ax.add_patch(high_box)
    ax.text(5.0, 5.25, "11 statistics", ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(5.0, 5.05, "incl. skew, kurt", ha='center', va='center', fontsize=7)

    # 4. 低偏度分支 (No)
    ax.annotate('', xy=(4.3, 4.2), xytext=(3.5, 4.1),
                arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.2))
    ax.text(3.9, 3.95, "No", fontsize=8, ha='center')
    low_box = mpatches.FancyBboxPatch((4.3, 3.9), 1.4, 0.7,
                                      boxstyle=mpatches.BoxStyle("Round", pad=0.03),
                                      facecolor=color_low, edgecolor='black')
    ax.add_patch(low_box)
    ax.text(5.0, 4.25, "9 statistics", ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(5.0, 4.05, "excl. skew, kurt", ha='center', va='center', fontsize=7)

    # 5. 合并到多粒度特征
    # 高偏度框右边缘中点 (5.7, 5.2) -> 多粒度框左边缘 (6.0, 5.2)
    ax.annotate('', xy=(6.0, 5.2), xytext=(5.7, 5.2),
                arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.2))
    # 低偏度框右边缘中点 (5.7, 4.2) -> 多粒度框左边缘 (6.0, 4.2)
    ax.annotate('', xy=(6.0, 4.2), xytext=(5.7, 4.2),
                arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.2))

    # 多粒度特征框（加宽）
    vec_box = mpatches.FancyBboxPatch((6.0, 3.8), 1.9, 1.6,
                                      boxstyle=mpatches.BoxStyle("Round", pad=0.05),
                                      facecolor=color_neutral, edgecolor='black', linewidth=1.2)
    ax.add_patch(vec_box)
    ax.text(6.95, 5.0, "Multi-Granularity", ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(6.95, 4.7, "Feature Vector", ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(6.95, 4.4, "M ≈ 836 dims", ha='center', va='center', fontsize=8, color='#2C3E50')

    # ========== Stage 2 背景框 ==========
    stage2_box = mpatches.FancyBboxPatch((8.2, 2.6), 3.5, 3.6,
                                         boxstyle=mpatches.BoxStyle("Round", pad=0.1),
                                         facecolor=color_bg_stage2, edgecolor='#A0B0C0', linewidth=1.2, linestyle='--')
    ax.add_patch(stage2_box)
    ax.text(8.4, 5.9, "Stage 2: Post-hoc Compression", fontsize=10, fontweight='bold', color='#2C3E50')
    ax.text(8.4, 5.6, "(After training once)", fontsize=8, style='italic', color='#555')

    # 6. 箭头从多粒度特征到训练
    ax.annotate('', xy=(8.2, 4.6), xytext=(7.9, 4.6),
                arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.5))

    # LightGBM 训练框
    train_box = mpatches.FancyBboxPatch((8.2, 4.0), 1.9, 1.2,
                                        boxstyle=mpatches.BoxStyle("Round", pad=0.05),
                                        facecolor=color_train, edgecolor='black', linewidth=1)
    ax.add_patch(train_box)
    ax.text(9.15, 4.8, "LightGBM Training &", ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(9.15, 4.5, "Importance Ranking", ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(9.15, 4.2, "trees=200, depth=10", ha='center', va='center', fontsize=7)
    ax.text(9.15, 4.0, "lr=0.05", ha='center', va='center', fontsize=7)

    # 7. 箭头到压缩
    ax.annotate('', xy=(10.3, 4.6), xytext=(10.1, 4.6),
                arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.2))

    # 压缩框
    comp_box = mpatches.FancyBboxPatch((10.3, 3.8), 1.5, 1.6,
                                       boxstyle=mpatches.BoxStyle("Round", pad=0.05),
                                       facecolor=color_compress, edgecolor='black', linewidth=1)
    ax.add_patch(comp_box)
    ax.text(11.05, 4.9, "Post-hoc", ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(11.05, 4.6, "Compression", ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(11.05, 4.3, "Top-k, η=0.95", ha='center', va='center', fontsize=7)
    ax.text(11.05, 4.05, "k ≈ 362 dims", ha='center', va='center', fontsize=7, color='#155724', fontweight='bold')
    ax.text(11.05, 3.8, "~56% compression", ha='center', va='center', fontsize=6, style='italic')

    # 8. 最终输出框
    out_box = mpatches.FancyBboxPatch((10.3, 1.6), 1.5, 1.0,
                                      boxstyle=mpatches.BoxStyle("Round", pad=0.05),
                                      facecolor=color_output, edgecolor='black', linewidth=1.2)
    ax.add_patch(out_box)
    ax.text(11.05, 2.2, "Final Threat", ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(11.05, 1.9, "Label", ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(11.05, 1.6, "(Benign/Malicious)", ha='center', va='center', fontsize=7)

    # 箭头：压缩框下边缘中点到输出框上边缘中点
    ax.annotate('', xy=(11.05, 2.6), xytext=(11.05, 3.8),
                arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.2))

    # 图例
    legend_elements = [
        mpatches.Patch(facecolor=color_high, edgecolor='black', label='High Skew (11 stats)'),
        mpatches.Patch(facecolor=color_low, edgecolor='black', label='Low Skew (9 stats)'),
        mpatches.Patch(facecolor=color_neutral, edgecolor='black', label='Feature / Data'),
        mpatches.Patch(facecolor=color_train, edgecolor='black', label='Training'),
        mpatches.Patch(facecolor=color_compress, edgecolor='black', label='Compression'),
        mpatches.Patch(facecolor=color_output, edgecolor='black', label='Output'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=7, frameon=True, title='Legend', bbox_to_anchor=(0.02, 0.02))

    # 底部注解
    ax.text(1.0, 1.2, "Compression ratio: 836 → 362 (~56%) with no F1 loss (0.9735 vs 0.9730)",
            fontsize=7, style='italic', color='#2C3E50', bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

    plt.tight_layout()
    plt.savefig(f'{OUTDIR}MSF_LGBM_framework.pdf', bbox_inches='tight')
    plt.savefig(f'{OUTDIR}MSF_LGBM_framework.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Framework figure saved: MSF_LGBM_framework.pdf / .png")

if __name__ == '__main__':
    draw_framework()