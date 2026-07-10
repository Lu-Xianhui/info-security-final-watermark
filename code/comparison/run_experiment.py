#!/usr/bin/env python3
"""
Tree-Ring vs Gaussian Shading -- 统一对比实验（新版，兼容 diffusers 0.39+）
使用标准 StableDiffusionPipeline，不依赖旧版自定义 pipeline 类。
"""
import argparse, os, sys, json, copy, time
from statistics import mean
from datetime import datetime

import torch
import numpy as np
from sklearn import metrics
from tqdm import tqdm

# 路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TREE_RING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Tree-ring', 'tree-ring-watermark-main')
GAUSSIAN_SHADING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Gaussian_shading', 'Gaussian-Shading-master')
sys.path.insert(0, GAUSSIAN_SHADING_ROOT)
sys.path.insert(0, TREE_RING_ROOT)

import optim_utils as tr_optim
from image_utils import transform_img, image_distortion as gs_distort
from watermark import Gaussian_Shading_chacha

from diffusers import StableDiffusionPipeline, DDIMScheduler, DPMSolverMultistepScheduler


# ============================================================
# DDIM 反演（独立实现，不依赖自定义 pipeline）
# ============================================================
def ddim_inversion(pipe, image_pt, num_steps=50, guidance_scale=1.0):
    """对图像做 DDIM 反演，恢复初始潜变量"""
    device = pipe.device
    dtype = pipe.unet.dtype

    # 获取空文本嵌入
    null_prompt = ""
    text_input = pipe.tokenizer(null_prompt, padding="max_length",
                                max_length=pipe.tokenizer.model_max_length,
                                truncation=True, return_tensors="pt")
    text_embeddings = pipe.text_encoder(text_input.input_ids.to(device))[0].to(dtype)

    # VAE 编码
    image_pt = image_pt.to(device=device, dtype=dtype)
    with torch.no_grad():
        latent_dist = pipe.vae.encode(image_pt).latent_dist
        latents = latent_dist.mode() * 0.18215

    # DDIM 反演
    ddim_scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    ddim_scheduler.set_timesteps(num_steps)
    timesteps = reversed(ddim_scheduler.timesteps)

    latents = latents * ddim_scheduler.init_noise_sigma

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)
        latent_input = torch.cat([latents] * 2) if guidance_scale > 1.0 else latents
        latent_input = ddim_scheduler.scale_model_input(latent_input, t)

        with torch.no_grad():
            noise_pred = pipe.unet(latent_input, t_tensor, encoder_hidden_states=text_embeddings).sample

        if guidance_scale > 1.0:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_text  # guidance_scale=1 for inversion

        prev_t = t - ddim_scheduler.config.num_train_timesteps // ddim_scheduler.num_inference_steps
        alpha_prod_t = ddim_scheduler.alphas_cumprod[t]
        alpha_prod_t_prev = (ddim_scheduler.alphas_cumprod[prev_t]
                             if prev_t >= 0 else ddim_scheduler.final_alpha_cumprod)

        latents = (alpha_prod_t_prev ** 0.5 *
                   ((alpha_prod_t ** -0.5 - alpha_prod_t_prev ** -0.5) * latents +
                    ((1 / alpha_prod_t_prev - 1) ** 0.5 - (1 / alpha_prod_t - 1) ** 0.5) * noise_pred) +
                   latents)

    return latents


def get_text_embedding(pipe, prompt=""):
    """获取文本嵌入"""
    text_input = pipe.tokenizer(prompt, padding="max_length",
                                max_length=pipe.tokenizer.model_max_length,
                                truncation=True, return_tensors="pt")
    return pipe.text_encoder(text_input.input_ids.to(pipe.device))[0]


def get_random_latents(pipe, generator=None):
    """采样随机潜变量"""
    num_channels = pipe.unet.config.in_channels
    shape = (1, num_channels, 64, 64)
    return torch.randn(shape, generator=generator, device=pipe.device, dtype=pipe.unet.dtype)


# ============================================================
# 设备 / 参数
# ============================================================
def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def build_parser():
    p = argparse.ArgumentParser(description='Tree-Ring vs Gaussian Shading 对比实验')
    p.add_argument('--num', default=50, type=int)
    p.add_argument('--steps', default=20, type=int)
    p.add_argument('--image_size', default=512, type=int)
    p.add_argument('--model', default='runwayml/stable-diffusion-v1-5')
    p.add_argument('--guidance_scale', default=7.5, type=float)
    p.add_argument('--output', default='./results/')
    p.add_argument('--save_images', action='store_true', default=True)
    p.add_argument('--max_save', default=5, type=int)
    p.add_argument('--seed', default=42, type=int)
    p.add_argument('--attack_only', default=None, choices=['clean', 'jpeg'])
    return p


def load_prompts(num):
    print(f"\n[2/4] 加载数据集 ({num} 条)...")
    try:
        from datasets import load_dataset
        ds = load_dataset('Gustavosta/Stable-Diffusion-Prompts', split='test')
        prompts = [ds[i]['Prompt'] for i in range(min(num, len(ds)))]
        while len(prompts) < num:
            prompts.append(ds[len(prompts) % len(ds)]['Prompt'])
        print(f"      [OK] {len(prompts)} prompts from HF")
        return prompts
    except Exception as e:
        print(f"      [WARN] HF dataset failed: {e}, using built-in")
        builtin = [
            "A beautiful sunset over the ocean", "A cat sitting on a wooden table",
            "A modern city skyline at night", "A peaceful forest with sunlight",
            "A red sports car on a mountain road", "A cozy living room with a fireplace",
            "A delicious plate of pasta with basil", "A majestic eagle flying over mountains",
            "A serene lake surrounded by autumn trees", "An astronaut riding a horse on Mars",
            "A vintage steam train crossing a bridge", "A colorful coral reef with tropical fish",
            "A snow-covered cabin in the woods", "A busy street market in Tokyo at night",
            "A cup of coffee on a rainy window sill", "A field of sunflowers under blue sky",
            "A medieval castle on a hilltop", "A futuristic robot in a laboratory",
            "A pair of golden retrievers playing", "A hot air balloon festival at sunrise",
            "A cherry blossom tree in full bloom", "A lighthouse on a rocky coastline",
            "A space station orbiting Earth", "A traditional Japanese garden with koi pond",
            "A motorcycle parked in front of a diner", "A thunderstorm over a wheat field",
            "An underwater scene with dolphins", "A cozy bookstore with reading nooks",
            "A desert landscape with cactus at sunset", "A glass of red wine on a wooden barrel",
            "A Victorian-style mansion with garden", "A surfer riding a wave at dawn",
            "A close-up of a butterfly on a flower", "A street artist painting a mural",
            "A bowl of ramen with steam rising", "A snowy owl perched on a branch",
            "A grand piano in a candlelit room", "A safari jeep watching elephants",
            "A neon-lit alley in a cyberpunk city", "A picnic basket on a checkered blanket",
            "A Gothic cathedral interior", "A vintage typewriter with paper and roses",
            "A polar bear walking on ice", "A dancer in a flowing red dress",
            "A rustic bakery with fresh bread", "A Formula 1 car on a racetrack",
            "A tropical beach with palm trees", "A steampunk airship in the clouds",
            "A bonsai tree on a wooden stand", "A galaxy reflected in a mountain lake",
        ]
        prompts = (builtin * ((num // len(builtin)) + 1))[:num]
        print(f"      [OK] {len(prompts)} built-in prompts")
        return prompts


# ============================================================
# Tree-Ring 实验
# ============================================================
def run_tree_ring(pipe, device, prompts, args, attack_name, attack_kwargs):
    print(f"\n  >>> Tree-Ring [{attack_name}]")
    dtype = pipe.unet.dtype

    w_args = argparse.Namespace(
        w_channel=3, w_pattern='ring', w_mask_shape='circle',
        w_radius=10, w_measurement='l1_complex', w_injection='complex',
        w_seed=999999, w_pattern_const=0,
    )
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

    # get_watermarking_pattern 内部 FFT 在 pipe dtype (fp16) 上运行
    # ComplexHalf 精度有限但 injection/eval 时我们用 float32 latents 即可
    gt_patch = tr_optim.get_watermarking_pattern(pipe, w_args, device)
    no_w_metrics, w_metrics = [], []

    for i in tqdm(range(len(prompts)), desc=f"    TR [{attack_name}]"):
        seed = i + args.seed
        prompt = prompts[i]

        # 无水印
        tr_optim.set_random_seed(seed)
        init_no_w = get_random_latents(pipe)
        out_no_w = pipe(prompt, num_inference_steps=args.steps,
                        guidance_scale=args.guidance_scale,
                        height=args.image_size, width=args.image_size,
                        latents=init_no_w, output_type='pil').images[0]

        # 有水印
        init_w = copy.deepcopy(init_no_w)
        mask = tr_optim.get_watermarking_mask(init_w, w_args, device)
        init_w = tr_optim.inject_watermark(init_w, mask, gt_patch, w_args)
        out_w = pipe(prompt, num_inference_steps=args.steps,
                     guidance_scale=args.guidance_scale,
                     height=args.image_size, width=args.image_size,
                     latents=init_w, output_type='pil').images[0]

        # 攻击
        img_no_w_aug, img_w_aug = tr_optim.image_distortion(out_no_w, out_w, seed, attack_args)

        # DDIM 反演 + 检测
        t_no_w = transform_img(img_no_w_aug).unsqueeze(0).to(dtype)
        t_w = transform_img(img_w_aug).unsqueeze(0).to(dtype)
        rev_no_w = ddim_inversion(pipe, t_no_w, num_steps=args.steps)
        rev_w = ddim_inversion(pipe, t_w, num_steps=args.steps)

        no_m, w_m = tr_optim.eval_watermark(rev_no_w, rev_w, mask, gt_patch, w_args)
        no_w_metrics.append(-no_m)
        w_metrics.append(-w_m)

    preds = no_w_metrics + w_metrics
    labels = [0] * len(no_w_metrics) + [1] * len(w_metrics)
    fpr, tpr, _ = metrics.roc_curve(labels, preds, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    try:
        tpr_1pct = tpr[np.where(fpr < 0.01)[0][-1]]
    except IndexError:
        tpr_1pct = 0.0

    result = {'auc': float(auc), 'tpr_at_1pct_fpr': float(tpr_1pct),
              'no_w_metric_mean': float(mean(no_w_metrics)),
              'w_metric_mean': float(mean(w_metrics))}
    print(f"      AUC: {auc:.4f}  |  TPR@1%FPR: {tpr_1pct:.4f}")
    return result


# ============================================================
# Gaussian Shading 实验
# ============================================================
def run_gs(pipe, device, prompts, args, attack_name, attack_kwargs):
    print(f"\n  >>> Gaussian Shading [{attack_name}]")
    dtype = pipe.unet.dtype

    watermark = Gaussian_Shading_chacha(
        ch_factor=1, hw_factor=8, fpr=0.000001, user_number=1000000, device=device)

    attack_args = argparse.Namespace(
        jpeg_ratio=attack_kwargs.get('jpeg_ratio'),
        random_crop_ratio=attack_kwargs.get('crop_scale'),
        random_drop_ratio=None, gaussian_blur_r=attack_kwargs.get('gaussian_blur_r'),
        gaussian_std=attack_kwargs.get('gaussian_std'), median_blur_k=None,
        resize_ratio=None, sp_prob=None,
        brightness_factor=attack_kwargs.get('brightness_factor'),
    )

    acc_list = []
    for i in tqdm(range(len(prompts)), desc=f"    GS [{attack_name}]"):
        seed = i + args.seed
        prompt = prompts[i]

        torch.manual_seed(seed)
        np.random.seed(seed)
        init_w = watermark.create_watermark_and_return_w().to(dtype=pipe.unet.dtype)

        out = pipe(prompt, num_inference_steps=args.steps,
                   guidance_scale=args.guidance_scale,
                   height=args.image_size, width=args.image_size,
                   latents=init_w, output_type='pil').images[0]

        img_dist = gs_distort(out, seed, attack_args)

        t_w = transform_img(img_dist).unsqueeze(0).to(dtype).to(device)
        rev_w = ddim_inversion(pipe, t_w, num_steps=args.steps)

        acc = watermark.eval_watermark(rev_w)
        acc_list.append(acc)

    tpr_det, tpr_trace = watermark.get_tpr()
    n = len(prompts)
    result = {
        'tpr_detection': float(tpr_det / n),
        'tpr_traceability': float(tpr_trace / n),
        'mean_bit_accuracy': float(mean(acc_list) if acc_list else 0.0),
    }
    print(f"      TPR Det: {result['tpr_detection']:.4f}  |  TPR Trace: {result['tpr_traceability']:.4f}  |  Bit Acc: {result['mean_bit_accuracy']:.4f}")
    return result


# ============================================================
# 保存样本图像
# ============================================================
def save_samples(pipe, device, prompts, args, output_dir):
    print(f"\n[3/4] 保存水印图像样本...")
    img_dir = os.path.join(output_dir, 'sample_images')
    os.makedirs(img_dir, exist_ok=True)

    dtype = pipe.unet.dtype
    w_args = argparse.Namespace(
        w_channel=3, w_pattern='ring', w_mask_shape='circle',
        w_radius=10, w_measurement='l1_complex', w_injection='complex',
        w_seed=999999, w_pattern_const=0,
    )
    gt_patch = tr_optim.get_watermarking_pattern(pipe, w_args, device)
    gs_wm = Gaussian_Shading_chacha(ch_factor=1, hw_factor=8, fpr=0.000001, user_number=1000000, device=device)

    num_save = min(args.max_save, len(prompts))
    for i in range(num_save):
        seed = i + args.seed
        prompt = prompts[i]

        # Tree-Ring
        tr_optim.set_random_seed(seed)
        init_tr = get_random_latents(pipe)
        mask = tr_optim.get_watermarking_mask(init_tr, w_args, device)
        init_tr_w = tr_optim.inject_watermark(init_tr, mask, gt_patch, w_args)
        out_tr = pipe(prompt, num_inference_steps=args.steps,
                      guidance_scale=args.guidance_scale,
                      height=args.image_size, width=args.image_size,
                      latents=init_tr_w, output_type='pil').images[0]
        out_tr.save(os.path.join(img_dir, f'tree_ring_{i:03d}.png'))

        # Gaussian Shading
        torch.manual_seed(seed)
        np.random.seed(seed)
        init_gs = gs_wm.create_watermark_and_return_w().to(dtype=pipe.unet.dtype)
        out_gs = pipe(prompt, num_inference_steps=args.steps,
                      guidance_scale=args.guidance_scale,
                      height=args.image_size, width=args.image_size,
                      latents=init_gs, output_type='pil').images[0]
        out_gs.save(os.path.join(img_dir, f'gaussian_shading_{i:03d}.png'))

        # 无水印
        tr_optim.set_random_seed(seed)
        init_clean = get_random_latents(pipe)
        out_clean = pipe(prompt, num_inference_steps=args.steps,
                         guidance_scale=args.guidance_scale,
                         height=args.image_size, width=args.image_size,
                         latents=init_clean, output_type='pil').images[0]
        out_clean.save(os.path.join(img_dir, f'no_watermark_{i:03d}.png'))

    print(f"      已保存 {num_save} 组到 {img_dir}/")


# ============================================================
# Main
# ============================================================
def main():
    parser = build_parser()
    args = parser.parse_args()
    device = get_device()

    print("=" * 60)
    print("  Tree-Ring vs Gaussian Shading -- Comparison (v2)")
    print(f"  Device: {device}  |  Images: {args.num}  |  Steps: {args.steps}")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # 1. 加载标准 SD pipeline
    print(f"\n[1/4] Loading model: {args.model}")
    dtype = torch.float16 if device == 'cuda' else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model, torch_dtype=dtype, safety_checker=None,
        local_files_only=True,
    )
    pipe = pipe.to(device)
    # Monkey-patch: 添加自定义方法供 Tree-Ring optim_utils 使用
    pipe.get_random_latents = lambda: get_random_latents(pipe)
    pipe.get_text_embedding = lambda prompt="": get_text_embedding(pipe, prompt)
    print(f"      [OK] Model loaded")

    # 2. 加载提示词
    prompts = load_prompts(args.num)

    # 3. 保存样本
    if args.save_images:
        save_samples(pipe, device, prompts, args, args.output)

    # 4. 运行实验
    print(f"\n[4/4] 运行对比实验...")
    os.makedirs(args.output, exist_ok=True)

    attack_configs = {}
    if args.attack_only is None or args.attack_only == 'clean':
        attack_configs['clean'] = {'jpeg_ratio': None, 'r_degree': None, 'crop_scale': None,
                                   'crop_ratio': None, 'gaussian_blur_r': None, 'gaussian_std': None,
                                   'brightness_factor': None}
    if args.attack_only is None or args.attack_only == 'jpeg':
        attack_configs['jpeg50'] = {'jpeg_ratio': 50, 'r_degree': None, 'crop_scale': None,
                                    'crop_ratio': None, 'gaussian_blur_r': None, 'gaussian_std': None,
                                    'brightness_factor': None}

    all_results = {}
    for attack_name, attack_kwargs in attack_configs.items():
        print(f"\n{'='*50}\n  攻击类型: {attack_name}\n{'='*50}")
        results_this = {
            'tree_ring': run_tree_ring(pipe, device, prompts, args, attack_name, attack_kwargs),
            'gaussian_shading': run_gs(pipe, device, prompts, args, attack_name, attack_kwargs),
        }
        all_results[attack_name] = results_this

        with open(os.path.join(args.output, f'comparison_{attack_name}.json'), 'w') as f:
            json.dump(results_this, f, indent=2)

        tr = results_this['tree_ring']
        gs = results_this['gaussian_shading']
        print(f"\n  {'─'*50}")
        print(f"  [SUMMARY] {attack_name}")
        print(f"  {'指标':<28} {'Tree-Ring':<14} {'Gaussian Shading':<18}")
        print(f"  {'─'*50}")
        print(f"  {'AUC':<28} {tr['auc']:<14.4f} {'N/A':<18}")
        print(f"  {'TPR@1%FPR':<28} {tr['tpr_at_1pct_fpr']:<14.4f} {'N/A':<18}")
        print(f"  {'TPR (Detection)':<28} {'N/A':<14} {gs['tpr_detection']:<18.4f}")
        print(f"  {'TPR (Traceability)':<28} {'N/A':<14} {gs['tpr_traceability']:<18.4f}")
        print(f"  {'Mean Bit Accuracy':<28} {'N/A':<14} {gs['mean_bit_accuracy']:<18.4f}")
        print(f"  {'─'*50}")

    with open(os.path.join(args.output, 'comparison_summary.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  [DONE] Results saved to: {os.path.abspath(args.output)}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
