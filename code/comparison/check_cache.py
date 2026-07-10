"""Check if SD 1.5 model cache is complete"""
import os

cache_dir = r"C:\Users\Harekaze\.cache\huggingface\hub\models--runwayml--stable-diffusion-v1-5"
snapshots = os.path.join(cache_dir, "snapshots")

for d in os.listdir(snapshots):
    sp = os.path.join(snapshots, d)
    if not os.path.isdir(sp):
        continue
    print(f"\nSnapshot: {d}")
    for component in ["unet", "vae", "text_encoder", "safety_checker"]:
        comp_path = os.path.join(sp, component)
        if os.path.exists(comp_path):
            files = os.listdir(comp_path)
            total = sum(os.path.getsize(os.path.join(comp_path, f)) for f in files)
            status = "OK" if total > 1000000 else "MISSING"
            print(f"  {component}: {files} ({total/1024**2:.1f} MB) [{status}]")
        else:
            print(f"  {component}: NOT FOUND [MISSING]")
