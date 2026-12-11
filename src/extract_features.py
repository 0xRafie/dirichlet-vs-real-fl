"""Frozen DINOv2 ViT-S/14 CLS features for Fed-ISIC2019 (flwrlabs/fed-isic2019).

Paper Sec. IV-A. Preprocessing: RGB, bicubic resize to 224x224, ImageNet normalisation, CLS token of
facebook/dinov2-small, L2-normalised. Needs internet (Hugging Face); the paper run used a Kaggle T4 GPU.
Order: train split then test split, each sorted by center id (0..5), original row order inside a center.
Usage: python src/extract_features.py
Output: cache/features.npz with X_train, y_train, c_train, X_test, y_test, c_test.
"""
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoModel

OUT = Path(__file__).resolve().parent.parent / "cache" / "features.npz"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def load_split(split: str) -> pd.DataFrame:
    path = hf_hub_download("flwrlabs/fed-isic2019", f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path)
    df["_row"] = np.arange(len(df))
    return df.sort_values(["center", "_row"], kind="stable").reset_index(drop=True)


def to_tensor(img_field) -> np.ndarray:
    img = Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (arr - MEAN) / STD


@torch.no_grad()
def extract(model, df: pd.DataFrame, bs: int = 64) -> np.ndarray:
    feats = []
    for start in range(0, len(df), bs):
        batch = np.stack([to_tensor(x) for x in df["image"].iloc[start:start + bs]])
        out = model(pixel_values=torch.from_numpy(batch).to(DEVICE)).last_hidden_state[:, 0, :]
        feats.append(F.normalize(out.float(), p=2, dim=-1).cpu().numpy())
        if (start // bs) % 50 == 0:
            print(f"  {start + len(batch)}/{len(df)}", flush=True)
    return np.vstack(feats).astype(np.float32)


def main():
    OUT.parent.mkdir(exist_ok=True)
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(DEVICE).eval()
    t0 = time.time()
    data = {}
    for split in ("train", "test"):
        df = load_split(split)
        print(f"{split}: {len(df)} images, centers {sorted(df['center'].unique())}", flush=True)
        data[f"X_{split}"] = extract(model, df)
        data[f"y_{split}"] = df["label"].to_numpy(np.int64)
        data[f"c_{split}"] = df["center"].to_numpy(np.int64)
    np.savez_compressed(OUT, **data)
    print(f"saved {OUT} in {time.time() - t0:.0f}s: X_train {data['X_train'].shape}, X_test {data['X_test'].shape}")


if __name__ == "__main__":
    main()
