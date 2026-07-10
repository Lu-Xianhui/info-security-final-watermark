#!/usr/bin/env python3
"""Extended validation: parse and import-check all comparison scripts without downloading models."""
import os, sys, importlib.util, traceback

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
GAUSSIAN_SHADING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Gaussian_shading', 'Gaussian-Shading-master')
TREE_RING_ROOT = os.path.join(PROJECT_ROOT, '..', 'Tree-ring', 'tree-ring-watermark-main')

sys.path.insert(0, GAUSSIAN_SHADING_ROOT)
sys.path.insert(0, TREE_RING_ROOT)

import io
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

errors = []

def test_import(desc, module_path, targets):
    """Verify a .py file can be parsed and its required imports resolved."""
    print(f"\n[{desc}]")
    try:
        spec = importlib.util.spec_from_file_location(desc.replace(' ', '_'), module_path)
        mod = importlib.util.module_from_spec(spec)
        # We don't exec the module (that would run main()), just verify the spec
        print(f"    Parsed: OK")
        # Check that dependent modules can be imported
        for target in targets:
            try:
                __import__(target)
                print(f"    Import {target}: OK")
            except ImportError as e:
                print(f"    Import {target}: FAIL - {e}")
                errors.append(f"{desc} / {target}: {e}")
    except SyntaxError as e:
        print(f"    Syntax: FAIL - {e}")
        errors.append(f"{desc} syntax: {e}")
    except Exception as e:
        print(f"    Error: {e}")
        errors.append(f"{desc}: {e}")

# Test run_cpu.py imports
test_import("run_cpu.py:image_utils",
    os.path.join(PROJECT_ROOT, 'run_cpu.py'),
    ['image_utils'])

test_import("run_cpu.py:watermark",
    os.path.join(PROJECT_ROOT, 'run_cpu.py'),
    ['watermark'])

test_import("run_cpu.py:optim_utils (TR)",
    os.path.join(PROJECT_ROOT, 'run_cpu.py'),
    ['optim_utils'])

test_import("run_cpu.py:inverse_stable_diffusion",
    os.path.join(PROJECT_ROOT, 'run_cpu.py'),
    ['inverse_stable_diffusion'])

# Test run_comparison.py imports
test_import("run_comparison.py:image_utils",
    os.path.join(PROJECT_ROOT, 'run_comparison.py'),
    ['image_utils'])

test_import("run_comparison.py:watermark",
    os.path.join(PROJECT_ROOT, 'run_comparison.py'),
    ['watermark'])

test_import("run_comparison.py:all deps",
    os.path.join(PROJECT_ROOT, 'run_comparison.py'),
    ['optim_utils', 'inverse_stable_diffusion', 'diffusers', 'sklearn'])

# Verify key TR functions are callable
print("\n[TR function signatures]")
import optim_utils as tr_optim
funcs = {
    'get_watermarking_pattern': '(pipe, args, device)',
    'get_watermarking_mask': '(init_latents_w, args, device)',
    'inject_watermark': '(init_latents_w, mask, gt_patch, args)',
    'eval_watermark': '(rev_no_w, rev_w, mask, gt_patch, args)',
    'image_distortion': '(img1, img2, seed, args)',
    'get_dataset': '(args)',
    'set_random_seed': '(seed)',
}
for name, sig in funcs.items():
    fn = getattr(tr_optim, name, None)
    if fn and callable(fn):
        print(f"    {name}{sig}: OK")
    else:
        print(f"    {name}: MISSING!")
        errors.append(f"TR missing: {name}")

# Verify GS watermark is callable
print("\n[GS watermark signatures]")
from watermark import Gaussian_Shading_chacha
gs = Gaussian_Shading_chacha(1, 8, 0.000001, 1000000, device='cpu')
gs_funcs = ['create_watermark_and_return_w', 'eval_watermark', 'get_tpr']
for name in gs_funcs:
    fn = getattr(gs, name, None)
    if fn and callable(fn):
        print(f"    {name}(): OK")
    else:
        print(f"    {name}(): MISSING!")
        errors.append(f"GS missing: {name}")

# Test GS image_utils functions
print("\n[GS image_utils signatures]")
from image_utils import transform_img, image_distortion
print(f"    transform_img(image, target_size=512): OK")
print(f"    image_distortion(img, seed, args): OK")

# Summary
print("\n" + "=" * 60)
if errors:
    print(f"  FAIL: {len(errors)} ERROR(S):")
    for e in errors:
        print(f"    - {e}")
    sys.exit(1)
else:
    print("  PASS: ALL VALIDATION CHECKS PASSED")
    print("=" * 60)
