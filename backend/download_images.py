import argparse
import pandas as pd
import os
from tqdm import tqdm
import urllib.request
import urllib.error
import numpy as np
import time
import csv

# Argument parser for input TSV file
parser = argparse.ArgumentParser(description='Image Downloader for Fake News Dataset')
parser.add_argument('file', type=str, help='D:/MultimodalFakeNewsAI/data/multimodal_train.tsv')
parser.add_argument('--max-retries', type=int, default=3, help='Retries for temporary HTTP errors')
parser.add_argument('--timeout', type=int, default=20, help='HTTP timeout in seconds')
parser.add_argument('--delay', type=float, default=0.2, help='Delay between requests in seconds')
args = parser.parse_args()

# Load and clean DataFrame
df = pd.read_csv(args.file, sep="\t")
df = df.replace(np.nan, '', regex=True)
df.fillna('', inplace=True)

# Image folder (relative to script location or full path)
image_dir = "D:/MultimodalFakeNewsAI/data/images"
os.makedirs(image_dir, exist_ok=True)

num_failed = 0
num_downloaded = 0
num_skipped_existing = 0
failed_rows = []
pbar = tqdm(total=len(df), desc="Downloading images")

for index, row in df.iterrows():
    has_image = row.get("hasImage", False)
    image_url = row.get("image_url", "")
    image_id = row.get("id", "")

    if has_image and image_url and image_id:
        image_path = os.path.join(image_dir, f"{image_id}.jpg")
        try:
            if not os.path.exists(image_path):
                request = urllib.request.Request(
                    image_url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
                        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                        "Referer": "https://www.reddit.com/",
                    },
                )
                downloaded = False
                for attempt in range(args.max_retries):
                    try:
                        with urllib.request.urlopen(request, timeout=args.timeout) as response:
                            content = response.read()
                        with open(image_path, "wb") as f:
                            f.write(content)
                        num_downloaded += 1
                        downloaded = True
                        break
                    except urllib.error.HTTPError as e:
                        if e.code in (429, 500, 502, 503, 504) and attempt < args.max_retries - 1:
                            time.sleep((2 ** attempt) + args.delay)
                            continue
                        raise
                    except urllib.error.URLError:
                        if attempt < args.max_retries - 1:
                            time.sleep((2 ** attempt) + args.delay)
                            continue
                        raise
                if not downloaded:
                    raise RuntimeError("Download not completed after retries")
                if args.delay > 0:
                    time.sleep(args.delay)
            else:
                num_skipped_existing += 1
        except Exception as e:
            num_failed += 1
            failed_rows.append({"id": image_id, "image_url": image_url, "error": str(e)})
    pbar.update(1)

pbar.close()
failed_csv = "D:/MultimodalFakeNewsAI/data/failed_urls.csv"
if failed_rows:
    with open(failed_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "image_url", "error"])
        writer.writeheader()
        writer.writerows(failed_rows)

print("✅ Download complete.")
print(f"✅ Downloaded: {num_downloaded}")
print(f"⏭️  Skipped existing: {num_skipped_existing}")
print(f"❌ Failed downloads: {num_failed}")
if failed_rows:
    print(f"📝 Failure log saved to: {failed_csv}")
