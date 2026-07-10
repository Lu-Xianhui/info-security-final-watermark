#!/usr/bin/env python3
"""生成报告所需的对比图表 —— 从实验结果 JSON 动态读取数据"""
import os, sys, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
FIGURES_DIR = os.path.join(PROJECT_ROOT, '..', 'report', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_results():
    """从 results/*.json 加载所有实验结果"""
    data = {}
    for fname in os.listdir(RESULTS_DIR):
        if fname.startswith('comparison_') and fname.endswith('.json') and 'summary' not in fname:
            attack_name = fname.replace('comparison_', '').replace('.json', '')
            with open(os.path.join(RESULTS_DIR, fname), 'r') as f:
                data[attack_name] = json.load(f)
    # 也尝试加载 summary
    summary_path = os.path.join(RESULTS_DIR, 'comparison_summary.json')
    if os.path.exists(summary_path):
        with open(summary_path, 'r') as f:
            summary = json.load(f)
            for k, v in summary.items():
                if k not in data:
                    data[k] = v
    return data


# ============================================================
# 1. 对比柱状图（动态数据）
# ============================================================
def plot_comparison_chart(data):
    """Tree-Ring vs Gaussian Shading 性能对比柱状图"""
    if not data:
        print("[SKIP] comparison_chart: no data")
        return

    # 收集所有攻击类型（clean, jpeg50, blur4, ...）
    attack_types = sorted(data.keys())
    
    # Tree-Ring 指标
    tr_metrics_names = ['AUC', 'TPR@1%FPR']
    gs_metrics_names = ['TPR Detection', 'TPR Traceability', 'Bit Accuracy']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(attack_types)))
    
    # --- Tree-Ring 面板 ---
    ax = axes[0]
    x = np.arange(len(tr_metrics_names))
    w = 0.8 / len(attack_types)
    for idx, atk in enumerate(attack_types):
        tr = data[atk].get('tree_ring', {})
        vals = []
        for m in tr_metrics_names:
            key = {'AUC': 'auc', 'TPR@1%FPR': 'tpr_at_1pct_fpr'}[m]
            vals.append(tr.get(key, 0))
        bars = ax.bar(x + (idx - len(attack_types)/2 + 0.5) * w, vals, w,
                      label=atk, color=colors[idx], edgecolor='white')
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('Score')
    ax.set_title('Tree-Ring Watermark Performance', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(tr_metrics_names)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.1)

    # --- Gaussian Shading 面板 ---
    ax = axes[1]
    x = np.arange(len(gs_metrics_names))
    for idx, atk in enumerate(attack_types):
        gs = data[atk].get('gaussian_shading', {})
        vals = []
        for m in gs_metrics_names:
            key = {'TPR Detection': 'tpr_detection', 'TPR Traceability': 'tpr_traceability',
                   'Bit Accuracy': 'mean_bit_accuracy'}[m]
            vals.append(gs.get(key, 0))
        bars = ax.bar(x + (idx - len(attack_types)/2 + 0.5) * w, vals, w,
                      label=atk, color=colors[idx], edgecolor='white')
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('Score')
    ax.set_title('Gaussian Shading Performance', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(gs_metrics_names)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'comparison_chart.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] comparison_chart.png")


# ============================================================
# 2. 鲁棒性下降图
# ============================================================
def plot_robustness_drop(data):
    """JPEG/Blur 攻击下各指标衰减百分比"""
    if 'clean' not in data:
        print("[SKIP] robustness_drop: no clean baseline")
        return

    clean_tr = data['clean'].get('tree_ring', {})
    clean_gs = data['clean'].get('gaussian_shading', {})

    # 找出所有非 clean 的攻击类型
    attack_types = [k for k in data if k != 'clean']

    if not attack_types:
        print("[SKIP] robustness_drop: no attack data")
        return

    categories = ['AUC\n(Tree-Ring)', 'TPR@1%FPR\n(Tree-Ring)',
                  'TPR Detection\n(GS)', 'TPR Trace\n(GS)', 'Bit Accuracy\n(GS)']
    clean_keys_tr = ['auc', 'tpr_at_1pct_fpr']
    clean_keys_gs = ['tpr_detection', 'tpr_traceability', 'mean_bit_accuracy']

    clean_vals = (
        [clean_tr.get(k, 0) for k in clean_keys_tr] +
        [clean_gs.get(k, 0) for k in clean_keys_gs]
    )

    n_attacks = len(attack_types)
    fig, axes = plt.subplots(1, n_attacks, figsize=(6 * n_attacks, 5))
    if n_attacks == 1:
        axes = [axes]

    for ax_idx, atk in enumerate(attack_types):
        ax = axes[ax_idx]
        atk_tr = data[atk].get('tree_ring', {})
        atk_gs = data[atk].get('gaussian_shading', {})
        atk_vals = (
            [atk_tr.get(k, 0) for k in clean_keys_tr] +
            [atk_gs.get(k, 0) for k in clean_keys_gs]
        )
        drop_pct = [(c - a) / c * 100 if c > 0 else 0 for c, a in zip(clean_vals, atk_vals)]

        x = np.arange(len(categories))
        w = 0.3
        ax.bar(x - w/2, clean_vals, w, label='Clean', color='#3498db')
        ax.bar(x + w/2, atk_vals, w, label=atk, color='#e67e22')

        for i, (c, a, d) in enumerate(zip(clean_vals, atk_vals, drop_pct)):
            ax.annotate(f'-{d:.1f}%', xy=(i + w/2, a),
                        xytext=(i + w/2, a - 0.12),
                        ha='center', fontsize=9, color='#c0392b',
                        arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.2))

        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=7)
        ax.set_ylabel('Score')
        ax.set_title(f'Robustness: Clean → {atk}', fontweight='bold')
        ax.legend(loc='upper right')
        ax.set_ylim(0, 1.1)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'robustness_drop.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] robustness_drop.png")


# ============================================================
# 3. ROC 曲线图（从 Tree-Ring FPR/TPR 数据绘制）
# ============================================================
def plot_roc_curves(data):
    """为每种攻击条件绘制 Tree-Ring ROC 曲线"""
    roc_data = {}
    for atk_name, atk_data in data.items():
        tr = atk_data.get('tree_ring', {})
        if '_fpr' in tr and '_tpr' in tr:
            roc_data[atk_name] = (tr['_fpr'], tr['_tpr'], tr.get('auc', 0))

    if not roc_data:
        print("[SKIP] roc_curve: no ROC data in results")
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = plt.cm.Set1(np.linspace(0, 1, len(roc_data)))
    for idx, (atk_name, (fpr, tpr, auc)) in enumerate(roc_data.items()):
        ax.plot(fpr, tpr, color=colors[idx], lw=2,
                label=f'{atk_name} (AUC={auc:.4f})')
    
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.3, label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Tree-Ring Watermark Detection ROC Curves', fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'roc_curve.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] roc_curve.png")


# ============================================================
# 4. 检测分数分布直方图（Tree-Ring 有水印 vs 无水印）
# ============================================================
def plot_distribution_hist(data):
    """Tree-Ring 有水印 / 无水印检测分数分布直方图"""
    hist_data = {}
    for atk_name, atk_data in data.items():
        tr = atk_data.get('tree_ring', {})
        if '_no_w_scores' in tr and '_w_scores' in tr:
            hist_data[atk_name] = (tr['_no_w_scores'], tr['_w_scores'])

    if not hist_data:
        print("[SKIP] distribution_hist: no score data in results")
        return

    n = len(hist_data)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4.5))
    if n == 1:
        axes = [axes]

    for idx, (atk_name, (no_w, w)) in enumerate(hist_data.items()):
        ax = axes[idx]
        bins = 20
        ax.hist(no_w, bins=bins, alpha=0.6, label='No Watermark', color='#3498db', edgecolor='white')
        ax.hist(w, bins=bins, alpha=0.6, label='Watermarked', color='#e74c3c', edgecolor='white')
        ax.set_xlabel('Detection Score')
        ax.set_ylabel('Count')
        ax.set_title(f'Score Distribution [{atk_name}]', fontweight='bold')
        ax.legend()

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'distribution_hist.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] distribution_hist.png")


# ============================================================
# 5. 水印样本图像拼接（从 sample_images/ 读取）
# ============================================================
def plot_sample_collage():
    """将无水印 / Tree-Ring / Gaussian Shading 样本拼接为对比图"""
    SAMPLE_DIR = os.path.join(RESULTS_DIR, 'sample_images')
    if not os.path.isdir(SAMPLE_DIR):
        print("[SKIP] sample_images: directory not found")
        return

    img_files = sorted(os.listdir(SAMPLE_DIR))
    no_wm_imgs = sorted([f for f in img_files if f.startswith('no_watermark')])
    tr_imgs = sorted([f for f in img_files if f.startswith('tree_ring')])
    gs_imgs = sorted([f for f in img_files if f.startswith('gaussian_shading')])

    num_samples = min(3, len(no_wm_imgs), len(tr_imgs), len(gs_imgs))

    if num_samples > 0:
        target_w, target_h = 256, 256
        rows = []
        for i in range(num_samples):
            imgs_row = []
            for prefix_imgs in [no_wm_imgs, tr_imgs, gs_imgs]:
                img = Image.open(os.path.join(SAMPLE_DIR, prefix_imgs[i]))
                img = img.resize((target_w, target_h), Image.LANCZOS)
                imgs_row.append(img)
            row_img = Image.new('RGB', (target_w * 3 + 10, target_h + 30), 'white')
            for j, img in enumerate(imgs_row):
                row_img.paste(img, (j * (target_w + 5), 30))
            rows.append(row_img)

        total_h = sum(r.size[1] for r in rows)
        collage = Image.new('RGB', (target_w * 3 + 10, total_h), 'white')
        y_offset = 0
        for r in rows:
            collage.paste(r, (0, y_offset))
            y_offset += r.size[1]
        collage.save(os.path.join(FIGURES_DIR, 'sample_comparison.png'))
        print(f"[OK] sample_comparison.png")

        if rows:
            rows[0].save(os.path.join(FIGURES_DIR, 'sample_single.png'))
            print(f"[OK] sample_single.png")


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 50)
    print("  Generate Figures from Experiment Results")
    print("=" * 50)

    data = load_results()
    if not data:
        print("[ERROR] No result JSON files found in results/.")
        print("  Run `python run_cpu.py --num 50 --steps 20` first.")
        sys.exit(1)

    print(f"  Loaded attacks: {list(data.keys())}")

    plot_comparison_chart(data)
    plot_robustness_drop(data)
    plot_roc_curves(data)
    plot_distribution_hist(data)
    plot_sample_collage()

    print(f"\n[DONE] All figures saved to: {os.path.abspath(FIGURES_DIR)}")


if __name__ == '__main__':
    main()
