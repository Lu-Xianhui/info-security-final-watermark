#!/usr/bin/env python3
"""下载模型并运行基本测试"""
import os, sys

# 添加 Gaussian Shading 源码路径
GS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'Gaussian_shading', 'Gaussian-Shading-master')
TR_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'Tree-ring', 'tree-ring-watermark-main')
sys.path.insert(0, GS_ROOT)
sys.path.insert(0, TR_ROOT)  # TR has higher priority for optim_utils

import torch
print(f"PyTorch: {torch.__version__}")
print(f"MPS available: {torch.backends.mps.is_available()}")

from inverse_stable_diffusion import InversableStableDiffusionPipeline
from diffusers import DPMSolverMultistepScheduler

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Using device: {device}")

model_id = 'runwayml/stable-diffusion-v1-5'
print(f"\nDownloading model: {model_id}")
print("This will download ~4GB. Please wait...\n")

try:
    pipe = InversableStableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.safety_checker = None
    print("✅ Model loaded!")

    # 测试生成
    print("\nGenerating test image (512x512, 20 steps)...")
    import time
    start = time.time()
    with torch.no_grad():
        output = pipe(
            "A beautiful cat sitting on a wooden table, high quality",
            num_inference_steps=20,
            guidance_scale=7.5,
            height=512,
            width=512,
        )
    elapsed = time.time() - start
    image = output.images[0]
    
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_output')
    os.makedirs(test_dir, exist_ok=True)
    image.save(os.path.join(test_dir, 'sd_test.png'))
    print(f"✅ Image saved! Generation time: {elapsed:.1f}s")

    # 测试 DDIM Inversion
    print("\nTesting DDIM Inversion...")
    from image_utils import transform_img
    tester_prompt = ''
    text_embeddings = pipe.get_text_embedding(tester_prompt)
    img_tensor = transform_img(image).unsqueeze(0).to(text_embeddings.dtype).to(device)
    image_latents = pipe.get_image_latents(img_tensor, sample=False)
    reversed_latents = pipe.forward_diffusion(
        latents=image_latents,
        text_embeddings=text_embeddings,
        guidance_scale=1,
        num_inference_steps=20,
    )
    print(f"✅ DDIM Inversion OK! Latent shape: {reversed_latents.shape}")

    # 测试 Tree-Ring watermark 注入
    print("\nTesting Tree-Ring watermark injection...")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     '..', 'Tree-ring', 'tree-ring-watermark-main'))
    import argparse
    from optim_utils import get_watermarking_pattern, get_watermarking_mask, inject_watermark
    
    # 创建假参数
    args = argparse.Namespace(
        w_channel=3, w_pattern='ring', w_radius=10,
        w_measurement='l1_complex', w_injection='complex',
        w_seed=999999, w_pattern_const=0,
    )
    
    init_latents = pipe.get_random_latents()
    gt_patch = get_watermarking_pattern(pipe, args, device)
    mask = get_watermarking_mask(init_latents, args, device)
    watermarked_latents = inject_watermark(init_latents, mask, gt_patch, args)
    print(f"✅ Tree-Ring watermark injected! Shape: {watermarked_latents.shape}")

    # 测试 Gaussian Shading watermark
    print("\nTesting Gaussian Shading watermark...")
    from watermark import Gaussian_Shading_chacha
    gs = Gaussian_Shading_chacha(channel_copy=1, hw_copy=8, fpr=0.000001, user_number=1000000, device=device)
    w_latents = gs.create_watermark_and_return_w()
    print(f"✅ Gaussian Shading watermark created! Shape: {w_latents.shape}")
    
    print("\n" + "="*60)
    print("🎉 ALL TESTS PASSED! Environment is fully ready.")
    print(f"   Generation speed: ~{elapsed:.1f}s per 512x512 image (20 steps)")
    print(f"   Estimated for 100 images: ~{elapsed*100/60:.0f} minutes")
    print("="*60)

except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
