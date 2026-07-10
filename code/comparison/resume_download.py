"""Resume download of SD 1.5 UNet weights using HTTP Range requests."""
import os, sys, time
import requests

URL = "https://huggingface.co/runwayml/stable-diffusion-v1-5/resolve/main/unet/diffusion_pytorch_model.safetensors"
DEST_INCOMPLETE = r"C:\Users\Harekaze\.cache\huggingface\hub\models--runwayml--stable-diffusion-v1-5\blobs\19da7aaa4b880e59d56843f1fcb4dd9b599c28a1d9d9af7c1143057c8ffae9f1.incomplete"
UNET_DIR = r"C:\Users\Harekaze\.cache\huggingface\hub\models--runwayml--stable-diffusion-v1-5\snapshots\451f4fe16113bff5a5d2269ed5ad43b0592e9a14\unet"

# Check current progress
existing_size = os.path.getsize(DEST_INCOMPLETE) if os.path.exists(DEST_INCOMPLETE) else 0
print(f"Existing partial file: {existing_size:,} bytes ({existing_size/1024**3:.2f} GB)")

# Get total file size from server
resp = requests.head(URL, timeout=30)
total_size = int(resp.headers.get("Content-Length", 0))
print(f"Total file size: {total_size:,} bytes ({total_size/1024**3:.2f} GB)")

if existing_size >= total_size:
    print("File already complete! Moving to unet directory...")
else:
    # Resume download
    headers = {"Range": f"bytes={existing_size}-"}
    print(f"Resuming from byte {existing_size:,} ({existing_size/total_size*100:.1f}%)...")
    
    resp = requests.get(URL, headers=headers, stream=True, timeout=600)
    resp.raise_for_status()
    
    remaining = total_size - existing_size
    downloaded = 0
    start_time = time.time()
    
    with open(DEST_INCOMPLETE, "ab") as f:
        for chunk in resp.iter_content(chunk_size=1024*1024):  # 1MB chunks
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                pct = (existing_size + downloaded) / total_size * 100
                elapsed = time.time() - start_time
                speed = downloaded / elapsed / 1024**2 if elapsed > 0 else 0
                print(f"\r  Progress: {existing_size+downloaded:,} / {total_size:,} ({pct:.1f}%)  Speed: {speed:.1f} MB/s", end="")
    
    print(f"\nDownload complete! Final size: {os.path.getsize(DEST_INCOMPLETE):,}")

# Now rename: copy from blobs to unet directory as diffusion_pytorch_model.safetensors
print("Copying to unet directory...")
import shutil
os.makedirs(UNET_DIR, exist_ok=True)
target = os.path.join(UNET_DIR, "diffusion_pytorch_model.safetensors")
# Remove the .incomplete suffix by reading and writing
with open(DEST_INCOMPLETE, "rb") as src:
    with open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)

print(f"SUCCESS: UNet weights saved to {target}")
print(f"Size: {os.path.getsize(target):,} bytes")

# Remove the incomplete file
os.remove(DEST_INCOMPLETE)
print("Cleaned up partial download file.")
