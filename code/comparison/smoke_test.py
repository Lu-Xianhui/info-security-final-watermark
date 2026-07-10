#!/usr/bin/env python3
"""Smoke test: verify all imports and basic model loading work"""
import os, sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TREE_RING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Tree-ring', 'tree-ring-watermark-main')
GAUSSIAN_SHADING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Gaussian_shading', 'Gaussian-Shading-master')
sys.path.insert(0, GAUSSIAN_SHADING_ROOT)
sys.path.insert(0, TREE_RING_ROOT)

# Fix Windows GBK encoding for emoji
import io
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("=" * 60)
print("  Smoke Test: Import Verification")
print("=" * 60)

errors = []

# Test 1: Basic imports
print("\n[1] Basic imports...")
try:
    import torch
    import numpy as np
    from sklearn import metrics
    from tqdm import tqdm
    from Crypto.Cipher import ChaCha20
    print(f"    PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
    print("    [PASS]")
except Exception as e:
    errors.append(f"Basic imports: {e}")
    print(f"    [FAIL] {e}")

# Test 2: diffusers imports
print("\n[2] diffusers imports...")
try:
    from diffusers import DPMSolverMultistepScheduler, DDIMScheduler
    print("    [PASS]")
except Exception as e:
    errors.append(f"diffusers: {e}")
    print(f"    [FAIL] {e}")

# Test 3: GS image_utils
print("\n[3] Gaussian Shading image_utils...")
try:
    from image_utils import transform_img, image_distortion as gs_distort
    print("    [PASS]")
except Exception as e:
    errors.append(f"GS image_utils: {e}")
    print(f"    [FAIL] {e}")

# Test 4: GS watermark
print("\n[4] Gaussian Shading watermark...")
try:
    from watermark import Gaussian_Shading_chacha, Gaussian_Shading
    gs = Gaussian_Shading_chacha(1, 8, 0.000001, 1000000, device='cpu')
    w = gs.create_watermark_and_return_w()
    print(f"    Watermark shape: {w.shape}, device: {w.device}")
    print("    [PASS]")
except Exception as e:
    errors.append(f"GS watermark: {e}")
    print(f"    [FAIL] {e}")

# Test 5: Tree-Ring optim_utils (has priority in sys.path)
print("\n[5] Tree-Ring optim_utils (primary)...")
try:
    import optim_utils as tr_optim
    assert hasattr(tr_optim, 'get_watermarking_pattern')
    assert hasattr(tr_optim, 'get_watermarking_mask')
    assert hasattr(tr_optim, 'inject_watermark')
    assert hasattr(tr_optim, 'eval_watermark')
    assert hasattr(tr_optim, 'image_distortion')
    assert hasattr(tr_optim, 'get_dataset')
    assert hasattr(tr_optim, 'set_random_seed')
    print("    [PASS] (all key functions present)")
except Exception as e:
    errors.append(f"TR optim_utils: {e}")
    print(f"    [FAIL] {e}")

# Test 6: GS optim_utils save_metrics (needs explicit import since TR has priority)
print("\n[6] GS optim_utils save_metrics (explicit)...")
try:
    import importlib.util
    gs_spec = importlib.util.spec_from_file_location(
        'gs_optim_utils',
        os.path.join(GAUSSIAN_SHADING_ROOT, 'optim_utils.py')
    )
    gs_optim = importlib.util.module_from_spec(gs_spec)
    gs_spec.loader.exec_module(gs_optim)
    assert hasattr(gs_optim, 'save_metrics')
    assert hasattr(gs_optim, 'get_dataset')
    print("    [PASS]")
except Exception as e:
    errors.append(f"GS optim_utils: {e}")
    print(f"    [FAIL] {e}")


# Test 7: Tree-Ring inverse_stable_diffusion
print("\n[7] Tree-Ring inverse_stable_diffusion...")
try:
    from inverse_stable_diffusion import InversableStableDiffusionPipeline
    print("    [PASS]")
except Exception as e:
    errors.append(f"TR inverse_sd: {e}")
    print(f"    [FAIL] {e}")

# Test 8: modified_stable_diffusion
print("\n[8] modified_stable_diffusion...")
try:
    import modified_stable_diffusion
    print("    [PASS]")
except Exception as e:
    errors.append(f"modified_sd: {e}")
    print(f"    [FAIL] {e}")

# Test 9: Scheduler import
print("\n[9] Scheduler loading (no model download)...")
try:
    from diffusers import DPMSolverMultistepScheduler
    print("    [PASS]")
except Exception as e:
    errors.append(f"Scheduler: {e}")
    print(f"    [FAIL] {e}")

# Summary
print("\n" + "=" * 60)
if errors:
    print(f"  FAIL: {len(errors)} ERROR(S) FOUND:")
    for e in errors:
        print(f"     - {e}")
else:
    print("  PASS: ALL 9 TESTS PASSED")
print("=" * 60)
sys.exit(len(errors))
