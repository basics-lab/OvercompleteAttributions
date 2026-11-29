"""Task 7: Flickr30k Image-Caption Similarity — CLIP ViT-B/32 (12 img patches + 4 caption segs, n = 16).

Design:
  - Resizes images to 240x240 so the 4x3 patch grid partitions into exact 60x80 tiles
    with heavy Gaussian blur masking.
  - Drops masked caption words for clean CLIP BPE text ablation.
  - Exploits exact 2^12 (4096) image + 2^4 (16) text embedding factorization using
    canonical LSB-first indexing to score all 2^16 pairs exactly.
"""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import torch

from src.tasks.base import AttributionTask, TaskInstance
from src.truth_table import seed_everything

ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE = ROOT / "artifacts" / "data" / "flickr30k"
MODEL_ID = "openai/clip-vit-base-patch32"
IMG_SIZE = 240  # Divisible by both 4 (60px) and 3 (80px)
N_ROWS, N_COLS = 4, 3
N_IMG = N_ROWS * N_COLS  # 12
N_TXT = 4
BLUR_RADIUS = 40


def _make_segments(n_words: int, n_seg: int = N_TXT) -> list[list[int]]:
    return [list(range(i * n_words // n_seg, (i + 1) * n_words // n_seg)) for i in range(n_seg)]


def _mask_caption_drop(words: list[str], txt_mask: np.ndarray, segments: list[list[int]]) -> str:
    kept = []
    for seg_i, present in enumerate(txt_mask):
        if present == 1:
            for wi in segments[seg_i]:
                kept.append(words[wi])
    return " ".join(kept) if kept else ""


def _load_flickr_records(n_need: int) -> list[dict]:
    img_dir = DATA_CACHE / "images"
    meta_path = DATA_CACHE / "metadata.json"
    if img_dir.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if len(meta) >= n_need:
            out = []
            for i, m in enumerate(meta[:n_need]):
                out.append({"image": Image.open(img_dir / f"{i:03d}.png").convert("RGB"), "caption": m["caption"]})
            return out

    import pandas as pd
    from huggingface_hub import hf_hub_download

    print("[FlickrCLIP] Downloading nlphuji/flickr30k test split (first run) ...")
    csv_path = hf_hub_download("nlphuji/flickr30k", "flickr_annotations_30k.csv", repo_type="dataset")
    zip_path = hf_hub_download("nlphuji/flickr30k", "flickr30k-images.zip", repo_type="dataset")
    df = pd.read_csv(csv_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(exist_ok=True)

    records, meta = [], []
    with zipfile.ZipFile(zip_path) as zf:
        for _, row in test_df.iterrows():
            if len(records) >= max(n_need, 30):
                break
            captions = ast.literal_eval(row["raw"])
            cap = captions[0].strip()
            if len(cap.split()) < N_TXT:
                continue
            with zf.open(f"flickr30k-images/{row['filename']}") as f:
                img = Image.open(f).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
            idx = len(records)
            img.save(img_dir / f"{idx:03d}.png")
            records.append({"image": img, "caption": cap})
            meta.append({"filename": row["filename"], "caption": cap})
    meta_path.write_text(json.dumps(meta, indent=2))
    return records[:n_need]


def _as_tensor(out) -> torch.Tensor:
    return out.pooler_output if hasattr(out, "pooler_output") else out


def _precompute_embeddings(
    image: Image.Image,
    words: list[str],
    segments: list[list[int]],
    model,
    processor,
    device: str,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute all 2^12 image embeddings and 2^4 text embeddings in canonical LSB-first order."""
    img_240 = image.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    orig_np = np.array(img_240, dtype=np.uint8)
    blur_np = np.array(img_240.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS)), dtype=np.uint8)
    ch, cw = IMG_SIZE // N_ROWS, IMG_SIZE // N_COLS  # 60, 80 exact!

    use_amp = device in ("cuda", "mps")

    # 2^12 image masks in canonical LSB-first order
    idx_img = np.arange(1 << N_IMG, dtype=np.uint32)
    bits_img = ((idx_img[:, None] >> np.arange(N_IMG, dtype=np.uint32)) & 1).astype(np.uint8)

    img_embs_list = []
    for s in range(0, len(bits_img), batch_size):
        bb = bits_img[s : s + batch_size]
        pil_batch = []
        for row in bb:
            arr = orig_np.copy()
            for pid in range(N_IMG):
                if row[pid] == 0:
                    r, c = pid // N_COLS, pid % N_COLS
                    arr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw] = blur_np[
                        r * ch : (r + 1) * ch, c * cw : (c + 1) * cw
                    ]
            pil_batch.append(Image.fromarray(arr))
        enc = processor(images=pil_batch, return_tensors="pt").to(device)
        with torch.inference_mode():
            if use_amp:
                with torch.autocast(device_type=device, dtype=torch.float16):
                    feats = _as_tensor(model.get_image_features(pixel_values=enc["pixel_values"])).float()
            else:
                feats = _as_tensor(model.get_image_features(pixel_values=enc["pixel_values"])).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
        img_embs_list.append(feats.cpu().numpy())
    img_embs = np.concatenate(img_embs_list, axis=0).astype(np.float32)

    # 2^4 text masks in canonical LSB-first order
    idx_txt = np.arange(1 << N_TXT, dtype=np.uint32)
    bits_txt = ((idx_txt[:, None] >> np.arange(N_TXT, dtype=np.uint32)) & 1).astype(np.uint8)
    captions = [_mask_caption_drop(words, row, segments) for row in bits_txt]
    enc_t = processor(text=captions, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.inference_mode():
        if use_amp:
            with torch.autocast(device_type=device, dtype=torch.float16):
                tfeats = _as_tensor(
                    model.get_text_features(input_ids=enc_t["input_ids"], attention_mask=enc_t["attention_mask"])
                ).float()
        else:
            tfeats = _as_tensor(
                model.get_text_features(input_ids=enc_t["input_ids"], attention_mask=enc_t["attention_mask"])
            ).float()
        tfeats = tfeats / tfeats.norm(dim=-1, keepdim=True)
    txt_embs = tfeats.cpu().numpy().astype(np.float32)
    return img_embs, txt_embs


class FlickrCLIPTask(AttributionTask):
    name = "flickr_clip"
    display_name = "Flickr30k (CLIP)"
    modality = "Multimodal"
    model_name = "CLIP ViT-B/32"
    elements_desc = "12 patches + 4 caption segs"
    primary_output = "score"

    def __init__(self, n_instances: int = 20, seed: int = 42, device: str = "cpu", batch_size: int = 128):
        super().__init__(n_instances=n_instances, seed=seed, device=device)
        self.batch_size = batch_size

    def load(self) -> None:
        seed_everything(self.seed)
        from transformers import CLIPModel, CLIPProcessor

        print(f"[FlickrCLIP] Loading {MODEL_ID} on {self.device} ...")
        model = CLIPModel.from_pretrained(MODEL_ID).to(self.device)
        processor = CLIPProcessor.from_pretrained(MODEL_ID)
        model.eval()

        records = _load_flickr_records(self.n_instances)
        img_w = (1 << np.arange(N_IMG, dtype=np.int32))
        txt_w = (1 << np.arange(N_TXT, dtype=np.int32))

        self.instances = []
        for out_idx, rec in enumerate(records):
            words = rec["caption"].split()
            segments = _make_segments(len(words), N_TXT)
            img_embs, txt_embs = _precompute_embeddings(
                rec["image"], words, segments, model, processor, self.device, batch_size=self.batch_size
            )
            print(f"[FlickrCLIP] Precomputed embeddings {out_idx + 1}/{len(records)}")

            def make_eval(ie: np.ndarray, te: np.ndarray):
                def evaluate_fn(masks: np.ndarray) -> dict[str, np.ndarray]:
                    masks = np.asarray(masks, dtype=np.int32)
                    i_idx = (masks[:, :N_IMG] * img_w).sum(axis=1)
                    t_idx = (masks[:, N_IMG:] * txt_w).sum(axis=1)
                    sim = np.sum(ie[i_idx] * te[t_idx], axis=1).astype(np.float32)
                    return {"score": sim}

                return evaluate_fn

            self.instances.append(
                TaskInstance(
                    name=f"{self.name}_{out_idx:03d}",
                    n=16,
                    evaluate_fn=make_eval(img_embs, txt_embs),
                    metadata={
                        "caption": rec["caption"],
                        "segments": [" ".join(words[j] for j in seg) for seg in segments],
                    },
                )
            )
