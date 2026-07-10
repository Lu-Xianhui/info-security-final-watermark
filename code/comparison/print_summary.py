#!/usr/bin/env python3
"""Print experiment summary from JSON results."""
import json, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

path = os.path.join(os.path.dirname(__file__), 'results', 'comparison_summary.json')
try:
    d = json.load(open(path, 'r', encoding='utf-8'))
except FileNotFoundError:
    print(f'[ERROR] Results not found: {path}')
    sys.exit(1)

print()
for atk_name, atk_data in d.items():
    tr = atk_data['tree_ring']
    gs = atk_data['gaussian_shading']
    print(f'========== {atk_name} ==========')
    print(f'  Tree-Ring:')
    print(f'    AUC = {tr["auc"]:.4f}')
    print(f'    TPR@1%FPR = {tr["tpr_at_1pct_fpr"]:.4f}')
    if tr.get('psnr_db'):
        print(f'    PSNR = {tr["psnr_db"]:.2f} dB  |  SSIM = {tr["ssim"]:.4f}')
    print(f'  Gaussian Shading:')
    print(f'    TPR Detection = {gs["tpr_detection"]:.4f}')
    print(f'    TPR Traceability = {gs["tpr_traceability"]:.4f}')
    print(f'    Mean Bit Accuracy = {gs["mean_bit_accuracy"]:.4f}')
    if gs.get('fpr_detection') is not None:
        print(f'    FPR Detection (no-wm) = {gs["fpr_detection"]:.4f}')
        print(f'    Bit Acc (no-wm) = {gs.get("mean_bit_accuracy_no_wm", "N/A")}')
    if gs.get('psnr_db'):
        print(f'    PSNR = {gs["psnr_db"]:.2f} dB  |  SSIM = {gs["ssim"]:.4f}')
    print()
print('DONE')
