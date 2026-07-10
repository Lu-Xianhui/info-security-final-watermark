#!/usr/bin/env python3
"""
Tree-Ring vs Gaussian Shading 统一对比实验
===========================================
基于两篇论文的开源代码，在完全相同条件下对比：
- Tree-Ring Watermark (NeurIPS 2023): 傅里叶频域环形水印
- Gaussian Shading (CVPR 2024): 分布保持采样水印

支持 CPU / CUDA / MPS 自动检测。
用法:
    python run_comparison.py --num 50 --steps 20 --output ./results/
    python run_comparison.py --num 50 --steps 20 --attack jpeg --jpeg_ratio 50
"""

import argparse
import os
import sys
import json
import copy
import time
from tqdm import tqdm
from statistics import mean, stdev

import torch
import numpy as np
from sklearn import metrics

# ============================================================
# 路径设置：将两个项目的源码目录加入 Python path
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TREE_RING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Tree-ring', 'tree-ring-watermark-main')
GAUSSIAN_SHADING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Gaussian_shading', 'Gaussian-Shading-master')

sys.path.insert(0, GAUSSIAN_SHADING_ROOT)
sys.path.insert(0, TREE_RING_ROOT)

# ============================================================
# 导入共用基础设施
# ============================================================
# TR 的 optim_utils 优先（含所有 TR watermark 函数 + get_dataset）
import optim_utils as tr_optim

# GS 专属模块（TR 路径没有这些，Python 会 fallback 到 GS 路径）
from image_utils import transform_img, image_distortion as gs_image_distortion
from watermark import Gaussian_Shading, Gaussian_Shading_chacha

# GS 的 save_metrics 只存在于 GS optim_utils，用 importlib 显式导入
import importlib
gs_optim_spec = importlib.util.spec_from_file_location(
    'gs_optim_utils',
    os.path.join(GAUSSIAN_SHADING_ROOT, 'optim_utils.py')
)
gs_optim_utils = importlib.util.module_from_spec(gs_optim_spec)
gs_optim_spec.loader.exec_module(gs_optim_utils)
save_metrics = gs_optim_utils.save_metrics

# 共用：inverse_stable_diffusion（两版基本一致，TR 优先）
from inverse_stable_diffusion import InversableStableDiffusionPipeline
from diffusers import DPMSolverMultistepScheduler, DDIMScheduler


def get_device():
    """自动检测最佳设备"""
    if torch.cuda.is_available():
        return 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'


def setup_model(args):
    """加载 Stable Diffusion 模型（共用）"""
    device = get_device()
    print(f"[INFO] Using device: {device}")

    dtype = torch.float16 if device == 'cuda' else torch.float32

    # Try DPMSolver scheduler (SD 2.1 has it in scheduler/ subfolder)
    scheduler = None
    for subfolder in ['scheduler', None]:
        try:
            scheduler = DPMSolverMultistepScheduler.from_pretrained(
                args.model_path, subfolder=subfolder
            )
            break
        except (OSError, EnvironmentError, Exception):
            continue

    if scheduler is not None:
        pipe = InversableStableDiffusionPipeline.from_pretrained(
            args.model_path, scheduler=scheduler,
            torch_dtype=dtype, safety_checker=None,
        )
    else:
        print("[INFO] DPMSolver not available, using default scheduler")
        pipe = InversableStableDiffusionPipeline.from_pretrained(
            args.model_path,
            torch_dtype=dtype, safety_checker=None,
        )
    pipe = pipe.to(device)
    print(f"[INFO] Model loaded: {args.model_path}")
    return pipe, device


def get_dataset_fn(args):
    """加载数据集（使用 TR 的 optim_utils.get_dataset）"""
    # TR 的 get_dataset 使用 args.dataset 参数名
    if not hasattr(args, 'dataset') or args.dataset is None:
        args.dataset = args.dataset_path
    dataset, prompt_key = tr_optim.get_dataset(args)
    return dataset, prompt_key


def run_tree_ring(pipe, device, args, dataset, prompt_key):
    """运行 Tree-Ring Watermark 实验"""
    print("\n" + "=" * 60)
    print("  Tree-Ring Watermark (NeurIPS 2023)")
    print("=" * 60)

    tester_prompt = ''
    text_embeddings = pipe.get_text_embedding(tester_prompt)

    # 获取 watermark pattern
    gt_patch = tr_optim.get_watermarking_pattern(pipe, args, device)

    tr_results = {'no_w_metrics': [], 'w_metrics': []}

    # 构建攻击参数字典（用于 image_distortion）
    attack_args = copy.deepcopy(args)

    for i in tqdm(range(min(args.num, len(dataset))), desc="Tree-Ring"):
        seed = i + args.gen_seed
        current_prompt = dataset[i][prompt_key]

        # --- 无水印生成 ---
        tr_optim.set_random_seed(seed)
        init_latents_no_w = pipe.get_random_latents()
        outputs_no_w = pipe(
            current_prompt,
            num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            height=args.image_length,
            width=args.image_length,
            latents=init_latents_no_w,
        )
        orig_image_no_w = outputs_no_w.images[0]

        # --- 水印生成 ---
        init_latents_w = copy.deepcopy(init_latents_no_w)
        watermarking_mask = tr_optim.get_watermarking_mask(init_latents_w, args, device)
        init_latents_w = tr_optim.inject_watermark(init_latents_w, watermarking_mask, gt_patch, args)

        outputs_w = pipe(
            current_prompt,
            num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            height=args.image_length,
            width=args.image_length,
            latents=init_latents_w,
        )
        orig_image_w = outputs_w.images[0]

        # --- 攻击（使用 TR 的两图版 image_distortion）---
        orig_image_no_w_auged, orig_image_w_auged = tr_optim.image_distortion(
            orig_image_no_w, orig_image_w, seed, attack_args
        )

        # --- DDIM 反转 + 检测 ---
        img_no_w = transform_img(orig_image_no_w_auged).unsqueeze(0).to(text_embeddings.dtype).to(device)
        image_latents_no_w = pipe.get_image_latents(img_no_w, sample=False)
        reversed_latents_no_w = pipe.forward_diffusion(
            latents=image_latents_no_w,
            text_embeddings=text_embeddings,
            guidance_scale=1,
            num_inference_steps=args.num_inversion_steps,
        )

        img_w = transform_img(orig_image_w_auged).unsqueeze(0).to(text_embeddings.dtype).to(device)
        image_latents_w = pipe.get_image_latents(img_w, sample=False)
        reversed_latents_w = pipe.forward_diffusion(
            latents=image_latents_w,
            text_embeddings=text_embeddings,
            guidance_scale=1,
            num_inference_steps=args.num_inversion_steps,
        )

        no_w_metric, w_metric = tr_optim.eval_watermark(
            reversed_latents_no_w, reversed_latents_w,
            watermarking_mask, gt_patch, args
        )

        tr_results['no_w_metrics'].append(-no_w_metric)
        tr_results['w_metrics'].append(-w_metric)

    # --- ROC 计算 ---
    preds = tr_results['no_w_metrics'] + tr_results['w_metrics']
    t_labels = [0] * len(tr_results['no_w_metrics']) + [1] * len(tr_results['w_metrics'])
    fpr, tpr, _ = metrics.roc_curve(t_labels, preds, pos_label=1)
    auc = metrics.auc(fpr, tpr)

    # TPR@1%FPR
    try:
        low = tpr[np.where(fpr < 0.01)[0][-1]]
    except IndexError:
        low = 0.0

    print(f"\n[Tree-Ring Results]")
    print(f"  AUC: {auc:.4f}, TPR@1%FPR: {low:.4f}")

    return {'auc': float(auc), 'tpr_at_1pct_fpr': float(low)}


def run_gaussian_shading(pipe, device, args, dataset, prompt_key):
    """运行 Gaussian Shading 实验"""
    print("\n" + "=" * 60)
    print("  Gaussian Shading (CVPR 2024)")
    print("=" * 60)

    tester_prompt = ''
    text_embeddings = pipe.get_text_embedding(tester_prompt)

    # 使用 ChaCha20 版本（论文推荐，性能无损）
    watermark = Gaussian_Shading_chacha(
        args.channel_copy, args.hw_copy, args.fpr, args.user_number,
        device=device  # CPU 兼容
    )

    gs_results = {'acc': [], 'tpr_detection': None, 'tpr_traceability': None}

    # 构建攻击参数字典
    attack_args = copy.deepcopy(args)

    for i in tqdm(range(min(args.num, len(dataset))), desc="Gaussian Shading"):
        seed = i + args.gen_seed
        current_prompt = dataset[i][prompt_key]

        # --- 水印生成 ---
        torch.manual_seed(seed)
        np.random.seed(seed)
        init_latents_w = watermark.create_watermark_and_return_w()

        outputs = pipe(
            current_prompt,
            num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            height=args.image_length,
            width=args.image_length,
            latents=init_latents_w,
        )
        image_w = outputs.images[0]

        # --- 攻击（使用 GS 的单图版 image_distortion）---
        image_w_distortion = gs_image_distortion(image_w, seed, attack_args)

        # --- DDIM 反转 + 检测 ---
        img_tensor = transform_img(image_w_distortion).unsqueeze(0).to(text_embeddings.dtype).to(device)
        image_latents_w = pipe.get_image_latents(img_tensor, sample=False)
        reversed_latents_w = pipe.forward_diffusion(
            latents=image_latents_w,
            text_embeddings=text_embeddings,
            guidance_scale=1,
            num_inference_steps=args.num_inversion_steps,
        )

        # 计算 bit accuracy
        acc_metric = watermark.eval_watermark(reversed_latents_w)
        gs_results['acc'].append(acc_metric)

    # --- 汇总 ---
    tpr_detection, tpr_traceability = watermark.get_tpr()
    num_samples = min(args.num, len(dataset))
    tpr_detection = tpr_detection / num_samples
    tpr_traceability = tpr_traceability / num_samples
    mean_acc = mean(gs_results['acc']) if gs_results['acc'] else 0.0

    print(f"\n[Gaussian Shading Results]")
    print(f"  TPR (Detection): {tpr_detection:.4f}")
    print(f"  TPR (Traceability): {tpr_traceability:.4f}")
    print(f"  Mean Bit Accuracy: {mean_acc:.4f}")

    return {
        'tpr_detection': float(tpr_detection),
        'tpr_traceability': float(tpr_traceability),
        'mean_bit_accuracy': float(mean_acc),
    }


def main(args):
    print("=" * 60)
    print("  Tree-Ring vs Gaussian Shading 统一对比实验")
    print(f"  Device: {get_device()}  |  Images: {args.num}  |  Steps: {args.num_inference_steps}")
    print("=" * 60)

    # 1. 加载模型
    pipe, device = setup_model(args)

    # 2. 加载数据集
    dataset, prompt_key = get_dataset_fn(args)
    print(f"[INFO] Dataset loaded: {len(dataset)} prompts")

    # 3. 运行两种方法
    results = {}

    if args.method in ['tree_ring', 'both']:
        results['tree_ring'] = run_tree_ring(pipe, device, args, dataset, prompt_key)

    if args.method in ['gaussian_shading', 'both']:
        results['gaussian_shading'] = run_gaussian_shading(pipe, device, args, dataset, prompt_key)

    # 4. 保存结果
    os.makedirs(args.output_path, exist_ok=True)

    # 生成描述性文件名
    attack_desc = "clean"
    if args.jpeg_ratio is not None:
        attack_desc = f"jpeg{args.jpeg_ratio}"
    elif args.r_degree is not None:
        attack_desc = f"rot{args.r_degree}"
    elif args.gaussian_blur_r is not None:
        attack_desc = f"blur{args.gaussian_blur_r}"

    result_file = os.path.join(args.output_path, f'comparison_{args.run_name}_{attack_desc}.json')
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[INFO] Results saved to {result_file}")

    # 5. 输出对比表格
    print("\n" + "=" * 60)
    print("  对比汇总")
    print("=" * 60)
    print(f"{'Metric':<30} {'Tree-Ring':<15} {'Gaussian Shading':<15}")
    print("-" * 60)
    if 'tree_ring' in results:
        tr = results['tree_ring']
        print(f"{'AUC':<30} {tr['auc']:<15.4f} {'N/A':<15}")
        print(f"{'TPR@1%FPR':<30} {tr['tpr_at_1pct_fpr']:<15.4f} {'N/A':<15}")
    if 'gaussian_shading' in results:
        gs = results['gaussian_shading']
        print(f"{'TPR (Detection)':<30} {'N/A':<15} {gs['tpr_detection']:<15.4f}")
        print(f"{'TPR (Traceability)':<30} {'N/A':<15} {gs['tpr_traceability']:<15.4f}")
        print(f"{'Mean Bit Accuracy':<30} {'N/A':<15} {gs['mean_bit_accuracy']:<15.4f}")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Tree-Ring vs Gaussian Shading Comparison')

    # 实验配置
    parser.add_argument('--run_name', default='comparison', type=str)
    parser.add_argument('--method', default='both', choices=['tree_ring', 'gaussian_shading', 'both'])
    parser.add_argument('--num', default=50, type=int, help='测试图像数量')
    parser.add_argument('--image_length', default=512, type=int)
    parser.add_argument('--output_path', default='./results/', type=str)

    # 模型配置
    parser.add_argument('--model_path', default='runwayml/stable-diffusion-v1-5')
    parser.add_argument('--guidance_scale', default=7.5, type=float)
    parser.add_argument('--num_inference_steps', default=20, type=int)
    parser.add_argument('--num_inversion_steps', default=None, type=int)
    parser.add_argument('--gen_seed', default=0, type=int)

    # 数据集
    parser.add_argument('--dataset', default='Gustavosta/Stable-Diffusion-Prompts', type=str,
                        help='HuggingFace dataset name')
    # 兼容 GS 的参数名
    parser.add_argument('--dataset_path', default=None, type=str,
                        help='Alias for --dataset (GS compatibility)')

    # Tree-Ring 参数
    parser.add_argument('--w_channel', default=3, type=int)
    parser.add_argument('--w_pattern', default='ring')
    parser.add_argument('--w_mask_shape', default='circle')
    parser.add_argument('--w_radius', default=10, type=int)
    parser.add_argument('--w_measurement', default='l1_complex')
    parser.add_argument('--w_injection', default='complex')
    parser.add_argument('--w_seed', default=999999, type=int)
    parser.add_argument('--w_pattern_const', default=0, type=float)

    # Gaussian Shading 参数
    parser.add_argument('--channel_copy', default=1, type=int)
    parser.add_argument('--hw_copy', default=8, type=int)
    parser.add_argument('--fpr', default=0.000001, type=float)
    parser.add_argument('--user_number', default=1000000, type=int)
    parser.add_argument('--chacha', action='store_true', default=True)

    # 攻击参数（TR 命名）
    parser.add_argument('--r_degree', default=None, type=float)
    parser.add_argument('--jpeg_ratio', default=None, type=int)
    parser.add_argument('--crop_scale', default=None, type=float)
    parser.add_argument('--crop_ratio', default=None, type=float)
    parser.add_argument('--gaussian_blur_r', default=None, type=int)
    parser.add_argument('--gaussian_std', default=None, type=float)
    parser.add_argument('--brightness_factor', default=None, type=float)

    # 攻击参数（GS 命名，兼容）
    parser.add_argument('--random_crop_ratio', default=None, type=float)
    parser.add_argument('--random_drop_ratio', default=None, type=float)
    parser.add_argument('--median_blur_k', default=None, type=int)
    parser.add_argument('--resize_ratio', default=None, type=float)
    parser.add_argument('--sp_prob', default=None, type=float)

    args = parser.parse_args()

    # 参数名兼容：如果用了 dataset_path 则覆盖 dataset
    if args.dataset_path is not None:
        args.dataset = args.dataset_path
    else:
        args.dataset_path = args.dataset

    if args.num_inversion_steps is None:
        args.num_inversion_steps = args.num_inference_steps

    main(args)
