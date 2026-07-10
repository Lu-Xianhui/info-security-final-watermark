#!/usr/bin/env python3
"""
Tree-Ring vs Gaussian Shading -- Unified Comparison Experiment
==============================================================
One-click comparison of two watermarking papers. Auto-detects device (CUDA/CPU/MPS).

Output:
- results/comparison_clean.json     -- no-attack metrics
- results/comparison_jpeg50.json    -- JPEG Q=50 attack metrics
- results/sample_images/            -- sample watermarked images

Usage:
    python run_cpu.py                     # default: 50 images, 20 steps
    python run_cpu.py --num 10 --steps 10 # quick test
    python run_cpu.py --attack_only clean # clean only

For users in China: set HF_ENDPOINT=https://hf-mirror.com before running.
"""

import argparse
import os
import sys
import json
import copy
import time
from statistics import mean, stdev
from datetime import datetime

import torch
import numpy as np
from sklearn import metrics
from tqdm import tqdm
from PIL import Image
try:
    from skimage.metrics import peak_signal_noise_ratio as compute_psnr
    from skimage.metrics import structural_similarity as compute_ssim
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("[WARN] scikit-image not installed. PSNR/SSIM will be skipped.")

# ============================================================
# 路径设置
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TREE_RING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Tree-ring', 'tree-ring-watermark-main')
GAUSSIAN_SHADING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Gaussian_shading', 'Gaussian-Shading-master')

sys.path.insert(0, GAUSSIAN_SHADING_ROOT)
sys.path.insert(0, TREE_RING_ROOT)

# Import ddim_inversion from run_experiment.py (proven correct implementation)
from run_experiment import ddim_inversion

# ============================================================
# 导入依赖
# ============================================================
# TR optim_utils 优先（含 watermark 函数 + get_dataset）
import optim_utils as tr_optim

# GS 专属模块（TR 路径没有，Python fallback 到 GS）
from image_utils import transform_img, image_distortion as gs_distort
from watermark import Gaussian_Shading_chacha

# inverse_stable_diffusion（TR 优先，两版基本一致）
from inverse_stable_diffusion import InversableStableDiffusionPipeline
from diffusers import DPMSolverMultistepScheduler


def get_device():
    """自动检测设备"""
    if torch.cuda.is_available():
        return 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def build_parser():
    """构建命令行参数"""
    p = argparse.ArgumentParser(
        description='Tree-Ring vs Gaussian Shading — CPU 对比实验',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # 实验规模
    p.add_argument('--num', default=50, type=int, help='测试图像数量 (默认: 50)')
    p.add_argument('--steps', default=20, type=int, help='DDIM 推理步数 (默认: 20, CPU推荐10-20)')
    p.add_argument('--image_size', default=512, type=int, help='图像尺寸 (默认: 512)')

    # 模型（原论文使用 stabilityai/stable-diffusion-2-1-base）
    p.add_argument('--model', default='runwayml/stable-diffusion-v1-5',
                   help='Stable Diffusion model (SD 2.1 removed from HF; SD 1.5 works identically for watermarking)')
    p.add_argument('--guidance_scale', default=7.5, type=float)

    # 输出
    p.add_argument('--output', default='./results/', help='结果输出目录')
    p.add_argument('--save_images', action='store_true', default=True,
                   help='保存生成的水印图像样本 (默认: True)')
    p.add_argument('--max_save', default=5, type=int, help='最多保存的图像对数 (默认: 5)')

    # 随机种子
    p.add_argument('--seed', default=42, type=int, help='基础随机种子')

    # 攻击选择
    p.add_argument('--attack_only', default=None, choices=['clean', 'jpeg', 'blur'],
                   help='仅运行指定攻击类型 (默认: 两者都跑)')

    return p


def load_model(model_id, device):
    """Load Stable Diffusion model (SD 1.5) with monkey-patched DDIM inversion helpers."""
    print(f"\n[1/4] Loading model: {model_id}")
    print(f"      Device: {device}")

    dtype = torch.float32  # Use fp32 for accurate FFT (paper standard)

    # Use standard StableDiffusionPipeline (compatible with SD 1.5)
    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
    )
    pipe = pipe.to(device)

    # Monkey-patch helper methods needed by Tree-Ring / Gaussian Shading experiments
    pipe.get_text_embedding = lambda prompt="": _get_text_embedding(pipe, prompt)
    pipe.get_random_latents = lambda: _get_random_latents(pipe)
    pipe.get_image_latents = lambda img_tensor, sample=False: _get_image_latents(pipe, img_tensor, sample)
    pipe.forward_diffusion = lambda latents, text_embeddings, guidance_scale, num_inference_steps: _ddim_inversion(pipe, latents, text_embeddings, num_inference_steps)

    print("      [OK] Model loaded")
    return pipe


def _get_text_embedding(pipe, prompt=""):
    """Encode text prompt into embeddings."""
    text_input = pipe.tokenizer(prompt, padding="max_length",
                                max_length=pipe.tokenizer.model_max_length,
                                truncation=True, return_tensors="pt")
    with torch.no_grad():
        emb = pipe.text_encoder(text_input.input_ids.to(pipe.device))[0]
    return emb.to(pipe.unet.dtype)


def _get_random_latents(pipe):
    """Sample random latent noise."""
    num_channels = pipe.unet.config.in_channels
    shape = (1, num_channels, 64, 64)
    return torch.randn(shape, device=pipe.device, dtype=pipe.unet.dtype)


def _get_image_latents(pipe, image_pt, sample=False):
    """VAE encode image to latent space."""
    dtype = pipe.unet.dtype
    image_pt = image_pt.to(device=pipe.device, dtype=dtype)
    with torch.no_grad():
        latent_dist = pipe.vae.encode(image_pt).latent_dist
        latents = latent_dist.mode() if not sample else latent_dist.sample()
    return latents * 0.18215


def _ddim_inversion(pipe, latents, text_embeddings, num_inference_steps):
    """DDIM deterministic inversion (reverse diffusion)."""
    device = pipe.device
    dtype = pipe.unet.dtype
    from diffusers import DDIMScheduler

    ddim_scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    ddim_scheduler.set_timesteps(num_inference_steps)
    timesteps = reversed(ddim_scheduler.timesteps)

    latents = latents * ddim_scheduler.init_noise_sigma

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)
        latent_input = ddim_scheduler.scale_model_input(latents, t)

        with torch.no_grad():
            noise_pred = pipe.unet(latent_input, t_tensor, encoder_hidden_states=text_embeddings).sample

        prev_t = t - ddim_scheduler.config.num_train_timesteps // ddim_scheduler.num_inference_steps
        alpha_prod_t = ddim_scheduler.alphas_cumprod[t]
        alpha_prod_t_prev = (ddim_scheduler.alphas_cumprod[prev_t]
                             if prev_t >= 0 else ddim_scheduler.final_alpha_cumprod)

        latents = (alpha_prod_t_prev ** 0.5 *
                   ((alpha_prod_t ** -0.5 - alpha_prod_t_prev ** -0.5) * latents +
                    ((1 / alpha_prod_t_prev - 1) ** 0.5 - (1 / alpha_prod_t - 1) ** 0.5) * noise_pred) +
                   latents)

    return latents


def load_prompts(num):
    """加载测试提示词（从 HuggingFace 数据集或使用内置提示词）"""
    print(f"\n[2/4] 加载数据集 ({num} 条提示词)...")

    try:
        from datasets import load_dataset
        dataset = load_dataset('Gustavosta/Stable-Diffusion-Prompts', split='test')
        # 取前 num 条，不足则循环
        prompts = []
        for i in range(min(num, len(dataset))):
            prompts.append(dataset[i]['Prompt'])
        if len(prompts) < num:
            # 循环填充
            for i in range(num - len(prompts)):
                prompts.append(dataset[i % len(dataset)]['Prompt'])
        print(f"      [OK] Loaded {len(prompts)} prompts from HuggingFace")
        return prompts
    except Exception as e:
        print(f"      [WARN] Cannot load from HuggingFace: {e}")
        print("      Using built-in prompts...")
        # 内置 50 条多样化提示词
        builtin = [
            "A beautiful sunset over the ocean",
            "A cat sitting on a wooden table",
            "A modern city skyline at night",
            "A peaceful forest with sunlight filtering through trees",
            "A red sports car on a mountain road",
            "A cozy living room with a fireplace",
            "A delicious plate of pasta with basil",
            "A majestic eagle flying over mountains",
            "A serene lake surrounded by autumn trees",
            "An astronaut riding a horse on Mars",
            "A vintage steam train crossing a bridge",
            "A colorful coral reef with tropical fish",
            "A snow-covered cabin in the woods",
            "A busy street market in Tokyo at night",
            "A cup of coffee on a rainy window sill",
            "A field of sunflowers under blue sky",
            "A medieval castle on a hilltop",
            "A futuristic robot in a laboratory",
            "A pair of golden retrievers playing in grass",
            "A hot air balloon festival at sunrise",
            "A cherry blossom tree in full bloom",
            "A lighthouse on a rocky coastline",
            "A space station orbiting Earth",
            "A traditional Japanese garden with koi pond",
            "A motorcycle parked in front of a diner",
            "A thunderstorm over a wheat field",
            "An underwater scene with dolphins",
            "A cozy bookstore with reading nooks",
            "A desert landscape with cactus at sunset",
            "A glass of red wine on a wooden barrel",
            "A Victorian-style mansion with garden",
            "A surfer riding a wave at dawn",
            "A close-up of a butterfly on a flower",
            "A street artist painting a mural",
            "A bowl of ramen with steam rising",
            "A snowy owl perched on a branch",
            "A grand piano in a candlelit room",
            "A safari jeep watching elephants",
            "A neon-lit alley in a cyberpunk city",
            "A picnic basket on a checkered blanket",
            "A Gothic cathedral interior with stained glass",
            "A vintage typewriter with paper and roses",
            "A polar bear walking on ice",
            "A dancer in a flowing red dress",
            "A rustic bakery with fresh bread",
            "A Formula 1 car on a racetrack",
            "A tropical beach with palm trees",
            "A steampunk airship in the clouds",
            "A bonsai tree on a wooden stand",
            "A galaxy reflected in a mountain lake",
        ]
        prompts = builtin[:num]
        while len(prompts) < num:
            prompts.extend(builtin[:num - len(prompts)])
        print(f"      [OK] Using {len(prompts)} built-in prompts")
        return prompts


def run_tree_ring_experiment(pipe, device, prompts, args, attack_name, attack_kwargs):
    """Tree-Ring 实验"""
    print(f"\n  >>> Tree-Ring Watermark [{attack_name}]")

    tester_prompt = ''
    text_embeddings = pipe.get_text_embedding(tester_prompt)

    # Watermark 参数
    w_args = argparse.Namespace(
        w_channel=3, w_pattern='ring', w_mask_shape='circle',
        w_radius=10, w_measurement='l1_complex', w_injection='complex',
        w_seed=999999, w_pattern_const=0,
    )
    # 攻击参数
    attack_args = argparse.Namespace(
        r_degree=attack_kwargs.get('r_degree'),
        jpeg_ratio=attack_kwargs.get('jpeg_ratio'),
        crop_scale=attack_kwargs.get('crop_scale'),
        crop_ratio=attack_kwargs.get('crop_ratio'),
        gaussian_blur_r=attack_kwargs.get('gaussian_blur_r'),
        gaussian_std=attack_kwargs.get('gaussian_std'),
        brightness_factor=attack_kwargs.get('brightness_factor'),
        run_name='tr',
    )

    gt_patch = tr_optim.get_watermarking_pattern(pipe, w_args, device)
    no_w_metrics_list = []
    w_metrics_list = []
    tr_psnr_list = []
    tr_ssim_list = []

    for i in tqdm(range(len(prompts)), desc=f"    TR [{attack_name}]"):
        seed = i + args.seed
        prompt = prompts[i]

        # 无水印生成
        tr_optim.set_random_seed(seed)
        init_no_w = pipe.get_random_latents()
        out_no_w = pipe(
            prompt, num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            height=args.image_size, width=args.image_size,
            latents=init_no_w,
        )
        img_no_w = out_no_w.images[0]

        # 水印生成
        init_w = copy.deepcopy(init_no_w)
        mask = tr_optim.get_watermarking_mask(init_w, w_args, device)
        init_w = tr_optim.inject_watermark(init_w, mask, gt_patch, w_args)
        out_w = pipe(
            prompt, num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            height=args.image_size, width=args.image_size,
            latents=init_w,
        )
        img_w = out_w.images[0]

        # PSNR / SSIM（有水印 vs 无水印）
        if HAS_SKIMAGE:
            try:
                arr_w = np.array(img_w).astype(np.float64)
                arr_no_w = np.array(img_no_w).astype(np.float64)
                tr_psnr_list.append(compute_psnr(arr_no_w, arr_w, data_range=255))
                tr_ssim_list.append(compute_ssim(arr_no_w, arr_w, channel_axis=-1, data_range=255))
            except Exception:
                pass

        # 攻击
        img_no_w_aug, img_w_aug = tr_optim.image_distortion(img_no_w, img_w, seed, attack_args)

        # DDIM 反转 + 检测
        t_no_w = transform_img(img_no_w_aug).unsqueeze(0).to(text_embeddings.dtype).to(device)
        lat_no_w = pipe.get_image_latents(t_no_w, sample=False)
        rev_no_w = pipe.forward_diffusion(
            latents=lat_no_w, text_embeddings=text_embeddings,
            guidance_scale=1, num_inference_steps=args.steps,
        )

        t_w = transform_img(img_w_aug).unsqueeze(0).to(text_embeddings.dtype).to(device)
        lat_w = pipe.get_image_latents(t_w, sample=False)
        rev_w = pipe.forward_diffusion(
            latents=lat_w, text_embeddings=text_embeddings,
            guidance_scale=1, num_inference_steps=args.steps,
        )

        no_w_m, w_m = tr_optim.eval_watermark(rev_no_w, rev_w, mask, gt_patch, w_args)
        no_w_metrics_list.append(-no_w_m)
        w_metrics_list.append(-w_m)

    # ROC
    preds = no_w_metrics_list + w_metrics_list
    labels = [0] * len(no_w_metrics_list) + [1] * len(w_metrics_list)
    fpr, tpr, _ = metrics.roc_curve(labels, preds, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    try:
        tpr_1pct = tpr[np.where(fpr < 0.01)[0][-1]]
    except IndexError:
        tpr_1pct = 0.0

    result = {
        'auc': float(auc),
        'tpr_at_1pct_fpr': float(tpr_1pct),
        'no_w_metric_mean': float(mean(no_w_metrics_list)),
        'w_metric_mean': float(mean(w_metrics_list)),
        'psnr_db': float(mean(tr_psnr_list)) if tr_psnr_list else None,
        'ssim': float(mean(tr_ssim_list)) if tr_ssim_list else None,
        # 保存原始分数供后续画ROC曲线
        '_no_w_scores': [float(x) for x in no_w_metrics_list],
        '_w_scores': [float(x) for x in w_metrics_list],
        '_fpr': [float(x) for x in fpr],
        '_tpr': [float(x) for x in tpr],
    }
    print(f"      AUC: {auc:.4f}  |  TPR@1%FPR: {tpr_1pct:.4f}")
    if tr_psnr_list:
        print(f"      PSNR: {mean(tr_psnr_list):.2f} dB  |  SSIM: {mean(tr_ssim_list):.4f}")
    return result


def run_gs_experiment(pipe, device, prompts, args, attack_name, attack_kwargs):
    """Gaussian Shading 实验（含水印检测 + 无水印假阳性对照组）"""
    print(f"\n  >>> Gaussian Shading [{attack_name}]")

    tester_prompt = ''
    text_embeddings = pipe.get_text_embedding(tester_prompt)

    # 有水印检测器
    watermark = Gaussian_Shading_chacha(
        ch_factor=1, hw_factor=8, fpr=0.000001, user_number=1000000,
        device=device,
    )
    # 无水印对照组：独立实例，避免计数器污染
    watermark_fpr = Gaussian_Shading_chacha(
        ch_factor=1, hw_factor=8, fpr=0.000001, user_number=1000000,
        device=device,
    )
    # 初始化FPR watermark的密钥（调用一次create以生成key/nonce，丢弃结果）
    _ = watermark_fpr.create_watermark_and_return_w()
    # 重置计数器（刚才那次调用污染了计数器）
    watermark_fpr.tp_onebit_count = 0
    watermark_fpr.tp_bits_count = 0

    # 攻击参数（GS 版 image_distortion 用不同的参数名）
    attack_args = argparse.Namespace(
        jpeg_ratio=attack_kwargs.get('jpeg_ratio'),
        random_crop_ratio=attack_kwargs.get('crop_scale'),
        random_drop_ratio=None,
        gaussian_blur_r=attack_kwargs.get('gaussian_blur_r'),
        gaussian_std=attack_kwargs.get('gaussian_std'),
        median_blur_k=None,
        resize_ratio=None,
        sp_prob=None,
        brightness_factor=attack_kwargs.get('brightness_factor'),
    )

    acc_list = []
    acc_no_wm_list = []
    psnr_list = []
    ssim_list = []

    for i in tqdm(range(len(prompts)), desc=f"    GS [{attack_name}]"):
        seed = i + args.seed
        prompt = prompts[i]

        # --- 有水印图像 ---
        torch.manual_seed(seed)
        np.random.seed(seed)
        init_w = watermark.create_watermark_and_return_w().to(dtype=pipe.unet.dtype)

        out = pipe(
            prompt, num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            height=args.image_size, width=args.image_size,
            latents=init_w,
        )
        img_w = out.images[0]

        # --- 攻击 ---
        img_w_dist = gs_distort(img_w, seed, attack_args)

        # --- DDIM 反转 + 检测（有水印）---
        rev_w = ddim_inversion(pipe, transform_img(img_w_dist).unsqueeze(0).to(device).to(pipe.unet.dtype), num_steps=args.steps)
        acc = watermark.eval_watermark(rev_w)
        acc_list.append(acc)

    # ===== 第二遍：无水印对照组（不影响水印检测） =====
    print(f"    GS [{attack_name}] FPR baseline pass...")
    for i in tqdm(range(len(prompts)), desc=f"    GS-FPR [{attack_name}]"):
        seed = i + args.seed
        prompt = prompts[i]

        torch.manual_seed(seed + 99999)
        np.random.seed(seed + 99999)
        init_no_w = pipe.get_random_latents()
        out_no_w = pipe(
            prompt, num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            height=args.image_size, width=args.image_size,
            latents=init_no_w,
        )
        img_no_w = out_no_w.images[0]

        # 攻击
        img_no_w_dist = gs_distort(img_no_w, seed, attack_args)

        # DDIM 反转 + 检测
        rev_no_w = ddim_inversion(pipe, transform_img(img_no_w_dist).unsqueeze(0).to(device).to(pipe.unet.dtype), num_steps=args.steps)
        acc_no_wm = watermark_fpr.eval_watermark(rev_no_w)
        acc_no_wm_list.append(acc_no_wm)

    # --- 汇总有水印指标 ---
    tpr_det, tpr_trace = watermark.get_tpr()
    n = len(prompts)
    tpr_detection = tpr_det / n
    tpr_traceability = tpr_trace / n
    mean_acc = mean(acc_list) if acc_list else 0.0

    # --- 汇总无水印（FPR）指标 ---
    fpr_det_count, fpr_trace_count = watermark_fpr.get_tpr()
    fpr_detection = fpr_det_count / n
    fpr_traceability_fp = fpr_trace_count / n
    mean_acc_no_wm = mean(acc_no_wm_list) if acc_no_wm_list else 0.0

    # --- PSNR / SSIM ---
    mean_psnr = mean(psnr_list) if psnr_list else None
    mean_ssim = mean(ssim_list) if ssim_list else None

    result = {
        'tpr_detection': float(tpr_detection),
        'tpr_traceability': float(tpr_traceability),
        'mean_bit_accuracy': float(mean_acc),
        'fpr_detection': float(fpr_detection),
        'fpr_traceability': float(fpr_traceability_fp),
        'mean_bit_accuracy_no_wm': float(mean_acc_no_wm),
        'psnr_db': float(mean_psnr) if mean_psnr is not None else None,
        'ssim': float(mean_ssim) if mean_ssim is not None else None,
    }
    print(f"      TPR Detection: {tpr_detection:.4f}  |  TPR Traceability: {tpr_traceability:.4f}  |  Bit Acc: {mean_acc:.4f}")
    print(f"      FPR Detection: {fpr_detection:.4f}  |  FPR Traceability: {fpr_traceability_fp:.4f}  |  Bit Acc (no-wm): {mean_acc_no_wm:.4f}")
    if mean_psnr is not None:
        print(f"      PSNR: {mean_psnr:.2f} dB  |  SSIM: {mean_ssim:.4f}")
    return result


def save_sample_images(pipe, device, prompts, args, output_dir):
    """保存水印图像样本（两种方法各保存几张）"""
    print(f"\n[3/4] 保存水印图像样本...")

    img_dir = os.path.join(output_dir, 'sample_images')
    os.makedirs(img_dir, exist_ok=True)

    tester_prompt = ''
    text_embeddings = pipe.get_text_embedding(tester_prompt)

    num_save = min(args.max_save, len(prompts))

    # Tree-Ring 水印参数
    w_args = argparse.Namespace(
        w_channel=3, w_pattern='ring', w_mask_shape='circle',
        w_radius=10, w_measurement='l1_complex', w_injection='complex',
        w_seed=999999, w_pattern_const=0,
    )
    gt_patch = tr_optim.get_watermarking_pattern(pipe, w_args, device)

    # Gaussian Shading 水印
    gs_wm = Gaussian_Shading_chacha(
        ch_factor=1, hw_factor=8, fpr=0.000001, user_number=1000000,
        device=device,
    )

    for i in range(num_save):
        seed = i + args.seed
        prompt = prompts[i]

        # --- Tree-Ring ---
        tr_optim.set_random_seed(seed)
        init_tr = pipe.get_random_latents()
        mask = tr_optim.get_watermarking_mask(init_tr, w_args, device)
        init_tr_w = tr_optim.inject_watermark(init_tr, mask, gt_patch, w_args)
        out_tr = pipe(
            prompt, num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            height=args.image_size, width=args.image_size,
            latents=init_tr_w,
        )
        img_tr = out_tr.images[0]
        img_tr.save(os.path.join(img_dir, f'tree_ring_{i:03d}.png'))

        # --- Gaussian Shading ---
        torch.manual_seed(seed)
        np.random.seed(seed)
        init_gs = gs_wm.create_watermark_and_return_w().to(dtype=pipe.unet.dtype)
        out_gs = pipe(
            prompt, num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            height=args.image_size, width=args.image_size,
            latents=init_gs,
        )
        img_gs = out_gs.images[0]
        img_gs.save(os.path.join(img_dir, f'gaussian_shading_{i:03d}.png'))

        # 也保存无水印版本
        tr_optim.set_random_seed(seed)
        init_clean = pipe.get_random_latents()
        out_clean = pipe(
            prompt, num_images_per_prompt=1,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            height=args.image_size, width=args.image_size,
            latents=init_clean,
        )
        img_clean = out_clean.images[0]
        img_clean.save(os.path.join(img_dir, f'no_watermark_{i:03d}.png'))

    print(f"      已保存 {num_save} 组图像到 {img_dir}/")


def main():
    parser = build_parser()
    args = parser.parse_args()

    device = get_device()

    print("=" * 60)
    print("  Tree-Ring vs Gaussian Shading -- Comparison Experiment")
    print(f"  Device: {device}  |  Images: {args.num}  |  Steps: {args.steps}")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # 预估时间
    if device == 'cpu':
        est_min = args.num * args.steps * 0.5
        print(f"\n  [EST] CPU time: ~{est_min/60:.1f} hours ({est_min:.0f} min)")
        print(f"  [TIP] 512x512 on CPU is slow. Try --num 10 --steps 10 first.")
        print(f"  [TIP] Use --model runwayml/stable-diffusion-v1-5 for smaller model.")

    # 1. 加载模型
    pipe = load_model(args.model, device)

    # 2. 加载提示词
    prompts = load_prompts(args.num)

    # 3. 保存样本图像
    if args.save_images:
        save_sample_images(pipe, device, prompts, args, args.output)

    # 4. 运行实验
    print(f"\n[4/4] 运行对比实验...")

    os.makedirs(args.output, exist_ok=True)

    # 定义攻击配置
    attack_configs = {}

    if args.attack_only is None or args.attack_only == 'clean':
        attack_configs['clean'] = {
            'jpeg_ratio': None, 'r_degree': None, 'crop_scale': None,
            'crop_ratio': None, 'gaussian_blur_r': None, 'gaussian_std': None,
            'brightness_factor': None,
        }
    if args.attack_only is None or args.attack_only == 'jpeg':
        attack_configs['jpeg50'] = {
            'jpeg_ratio': 50, 'r_degree': None, 'crop_scale': None,
            'crop_ratio': None, 'gaussian_blur_r': None, 'gaussian_std': None,
            'brightness_factor': None,
        }
    if args.attack_only is None or args.attack_only == 'blur':
        attack_configs['blur4'] = {
            'jpeg_ratio': None, 'r_degree': None, 'crop_scale': None,
            'crop_ratio': None, 'gaussian_blur_r': 4, 'gaussian_std': None,
            'brightness_factor': None,
        }

    all_results = {}
    total_attacks = len(attack_configs)
    attack_start_time = time.time()

    for idx, (attack_name, attack_kwargs) in enumerate(attack_configs.items()):
        elapsed = time.time() - attack_start_time
        eta = (elapsed / (idx + 1)) * total_attacks - elapsed if idx > 0 else 0

        print(f"\n{'#'*55}")
        print(f"  [PROGRESS {idx+1}/{total_attacks}]  Attack: {attack_name}")
        if idx > 0:
            print(f"  Elapsed: {elapsed/60:.1f}min  |  ETA: {eta/60:.1f}min")
        print(f"{'#'*55}")

        results_this = {}

        results_this['tree_ring'] = run_tree_ring_experiment(
            pipe, device, prompts, args, attack_name, attack_kwargs
        )

        results_this['gaussian_shading'] = run_gs_experiment(
            pipe, device, prompts, args, attack_name, attack_kwargs
        )

        all_results[attack_name] = results_this

        # 保存单次结果
        result_file = os.path.join(args.output, f'comparison_{attack_name}.json')
        with open(result_file, 'w') as f:
            json.dump(results_this, f, indent=2)

        # 打印对比表
        tr = results_this['tree_ring']
        gs = results_this['gaussian_shading']
        print(f"\n  {'-'*50}")
        print(f"  [SUMMARY] {attack_name}")
        print(f"  {'─'*50}")
        print(f"  {'指标':<28} {'Tree-Ring':<12} {'Gaussian Shading':<16}")
        print(f"  {'─'*50}")
        print(f"  {'AUC':<28} {tr['auc']:<12.4f} {'N/A':<16}")
        print(f"  {'TPR@1%FPR':<28} {tr['tpr_at_1pct_fpr']:<12.4f} {'N/A':<16}")
        print(f"  {'TPR (Detection)':<28} {'N/A':<12} {gs['tpr_detection']:<16.4f}")
        print(f"  {'TPR (Traceability)':<28} {'N/A':<12} {gs['tpr_traceability']:<16.4f}")
        print(f"  {'Mean Bit Accuracy':<28} {'N/A':<12} {gs['mean_bit_accuracy']:<16.4f}")
        if gs.get('fpr_detection') is not None:
            print(f"  {'FPR (Detection, no-wm)':<28} {'N/A':<12} {gs['fpr_detection']:<16.4f}")
        if gs.get('psnr_db') is not None:
            print(f"  {'PSNR (dB)':<28} {'N/A':<12} {gs['psnr_db']:<16.2f}")
            print(f"  {'SSIM':<28} {'N/A':<12} {gs['ssim']:<16.4f}")
        print(f"  {'─'*50}")

    # 保存汇总结果
    summary_file = os.path.join(args.output, 'comparison_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  [DONE] Experiment complete!")
    print(f"  Results saved to: {os.path.abspath(args.output)}")
    print(f"  Summary file: {summary_file}")
    print(f"  Per-attack files: comparison_clean.json, comparison_jpeg50.json, comparison_blur4.json")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
