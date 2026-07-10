#!/usr/bin/env python3
"""最简环境测试：验证 Stable Diffusion 模型能否加载并生成图像"""

import os
import sys

# 使用 Gaussian Shading 的代码库（更完整）
GS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Gaussian_shading', 'Gaussian-Shading-master')
sys.path.insert(0, GS_ROOT)

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
print(f"MPS: {torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else 'N/A'}")

# 尝试加载模型
from inverse_stable_diffusion import InversableStableDiffusionPipeline
from diffusers import DPMSolverMultistepScheduler

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

model_id = "stabilityai/stable-diffusion-2-1-base"
print(f"Loading model: {model_id}...")

try:
    scheduler = DPMSolverMultistepScheduler.from_pretrained(model_id, subfolder='scheduler')
    pipe = InversableStableDiffusionPipeline.from_pretrained(
        model_id,
        scheduler=scheduler,
        torch_dtype=torch.float32,
    )
    pipe.safety_checker = None
    pipe = pipe.to(device)
    print("✅ Model loaded successfully!")

    # 测试生成一张图
    prompt = "A cat sitting on a table"
    print(f"Generating: '{prompt}'...")
    with torch.no_grad():
        output = pipe(
            prompt,
            num_inference_steps=10,
            guidance_scale=7.5,
            height=512,
            width=512,
        )
    image = output.images[0]
    print(f"✅ Image generated: {image.size}")

    # 保存测试图
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_output')
    os.makedirs(test_dir, exist_ok=True)
    image.save(os.path.join(test_dir, 'test_generation.png'))
    print(f"✅ Saved to test_output/test_generation.png")

    # 测试 DDIM Inversion
    print("Testing DDIM Inversion...")
    from image_utils import transform_img
    tester_prompt = ''
    text_embeddings = pipe.get_text_embedding(tester_prompt)
    img_tensor = transform_img(image).unsqueeze(0).to(device)
    image_latents = pipe.get_image_latents(img_tensor, sample=False)
    reversed_latents = pipe.forward_diffusion(
        latents=image_latents,
        text_embeddings=text_embeddings,
        guidance_scale=1,
        num_inference_steps=10,
    )
    print(f"✅ DDIM Inversion OK, latent shape: {reversed_latents.shape}")

    print("\n🎉 All tests passed! Environment is ready.")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
