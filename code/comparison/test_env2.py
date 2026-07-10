#!/usr/bin/env python3
"""环境验证 + SD模型加载测试 (使用新版 diffusers API)"""

import os
import sys

GS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Gaussian_shading', 'Gaussian-Shading-master')
sys.path.insert(0, GS_ROOT)

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
print(f"MPS: {torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else 'N/A'}")

# 设备选择：优先 MPS (Apple Silicon), 其次 CUDA, 最后 CPU
if torch.cuda.is_available():
    device = 'cuda'
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'
print(f"Device: {device}")

# ============================================================
# 测试1: 直接使用新版 diffusers StableDiffusionPipeline
# ============================================================
print("\n[Test 1] Loading with modern diffusers API...")
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# 使用 SD 1.5 (更小、下载更快)
model_id = "runwayml/stable-diffusion-v1-5"

try:
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    print(f"✅ Modern pipeline loaded: {model_id}")
    
    # 生成一张小图测试
    print("Generating a test image (256x256, 10 steps)...")
    with torch.no_grad():
        output = pipe(
            "A cat",
            num_inference_steps=10,
            guidance_scale=7.5,
            height=256,
            width=256,
        )
    img = output.images[0]
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_output')
    os.makedirs(test_dir, exist_ok=True)
    img.save(os.path.join(test_dir, 'test_modern.png'))
    print(f"✅ Image saved ({img.size})")
    
except Exception as e:
    print(f"❌ Modern pipeline failed: {e}")
    import traceback
    traceback.print_exc()

# ============================================================
# 测试2: 尝试使用 GS 的 InversableStableDiffusionPipeline
# ============================================================
print("\n[Test 2] Loading with GS InversableStableDiffusionPipeline...")
try:
    from inverse_stable_diffusion import InversableStableDiffusionPipeline
    
    pipe2 = InversableStableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
    )
    pipe2.scheduler = DPMSolverMultistepScheduler.from_config(pipe2.scheduler.config)
    pipe2 = pipe2.to(device)
    pipe2.safety_checker = None
    print(f"✅ GS pipeline loaded")
    
    # 测试 DDIM Inversion
    from image_utils import transform_img
    tester_prompt = ''
    text_embeddings = pipe2.get_text_embedding(tester_prompt)
    
    img_tensor = transform_img(img).unsqueeze(0).to(text_embeddings.dtype).to(device)
    image_latents = pipe2.get_image_latents(img_tensor, sample=False)
    reversed_latents = pipe2.forward_diffusion(
        latents=image_latents,
        text_embeddings=text_embeddings,
        guidance_scale=1,
        num_inference_steps=10,
    )
    print(f"✅ DDIM Inversion OK, shape: {reversed_latents.shape}")
    
except Exception as e:
    print(f"❌ GS pipeline failed: {e}")
    import traceback
    traceback.print_exc()

print("\n📊 Environment Summary:")
print(f"   - Python packages: OK")
print(f"   - Device: {device}")
print(f"   - Next: Run comparison experiments")
