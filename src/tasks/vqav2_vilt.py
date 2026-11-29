"""Task 8: VQA v2 Visual Question Answering — ViLT (12 img patches + 4 question segs, n = 16).

Design:
  - Resizes images to 240x240 so the 4x3 grid covers 100% of pixels in exact 60x80 tiles.
  - Uses BERT's native '[MASK]' token for question segments and heavy Gaussian blur (r=40)
    for image patches.
  - Precomputes normalized image pixel tensors in NumPy/PyTorch for fast 2^16 inference.
  - Outputs both P(A* | x) and exact one-vs-rest log-odds of the unmasked top answer A*.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import torch

from src.tasks.base import AttributionTask, TaskInstance
from src.truth_table import logits_to_prob_and_logodds, seed_everything

ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE = ROOT / "artifacts" / "data" / "vqav2"
MODEL_ID = "dandelin/vilt-b32-finetuned-vqa"
MASK_TOKEN = "[MASK]"
IMG_SIZE = 224  # Exact ViT-B/32 multiple (7x7=49 patches!) -> 224x224 = fast!
N_ROWS, N_COLS = 4, 3
N_IMG = N_ROWS * N_COLS  # 12
N_TXT = 4
BLUR_RADIUS = 36


def _make_segments(n_words: int, n_seg: int = N_TXT) -> list[list[int]]:
    return [list(range(i * n_words // n_seg, (i + 1) * n_words // n_seg)) for i in range(n_seg)]


def _mask_question(words: list[str], txt_mask: np.ndarray, segments: list[list[int]]) -> str:
    out = list(words)
    for seg_i, present in enumerate(txt_mask):
        if present == 0:
            for wi in segments[seg_i]:
                out[wi] = MASK_TOKEN
    return " ".join(out)


def _load_vqav2_records(n_need: int) -> list[dict]:
    img_dir = DATA_CACHE / "images"
    meta_path = DATA_CACHE / "metadata.json"
    if img_dir.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if len(meta) >= n_need:
            return [
                {"image": Image.open(img_dir / f"{i:03d}.png").convert("RGB"), "question": m["question"]}
                for i, m in enumerate(meta[:n_need])
            ]

    from datasets import load_dataset

    print("[VQAv2ViLT] Streaming lmms-lab/VQAv2 validation split (first run) ...")
    ds = load_dataset("lmms-lab/VQAv2", split="validation", streaming=True)
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(exist_ok=True)

    records, meta = [], []
    seen_img_ids: set = set()
    for ex in ds:
        if len(records) >= max(n_need, 30):
            break
        iid = ex["image_id"]
        if iid in seen_img_ids:
            continue
        q = ex["question"].strip()
        if len(q.split()) < N_TXT:
            continue
        seen_img_ids.add(iid)
        img = ex["image"].convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
        idx = len(records)
        img.save(img_dir / f"{idx:03d}.png")
        records.append({"image": img, "question": q})
        meta.append({"image_id": int(iid), "question": q})
    meta_path.write_text(json.dumps(meta, indent=2))
    return records[:n_need]


def _build_grid_boxes(h: int, w: int, n_rows: int = N_ROWS, n_cols: int = N_COLS) -> list[tuple[int, int, int, int]]:
    """Exact partition of (h, w) covering 100% of pixels with zero unmasked edge strips."""
    ys = [r * h // n_rows for r in range(n_rows + 1)]
    xs = [c * w // n_cols for c in range(n_cols + 1)]
    boxes = []
    for r in range(n_rows):
        for c in range(n_cols):
            boxes.append((ys[r], ys[r + 1], xs[c], xs[c + 1]))
    return boxes


class VQAv2ViLTTask(AttributionTask):
    name = "vqav2_vilt"
    display_name = "VQA v2 (ViLT)"
    modality = "Multimodal"
    model_name = "ViLT"
    elements_desc = "12 patches + 4 Q segs"
    primary_output = "prob"

    def __init__(self, n_instances: int = 20, seed: int = 42, device: str = "cpu", batch_size: int = 128):
        super().__init__(n_instances=n_instances, seed=seed, device=device)
        self.batch_size = batch_size

    def load(self) -> None:
        seed_everything(self.seed)
        from transformers import ViltForQuestionAnswering, ViltProcessor

        print(f"[VQAv2ViLT] Loading {MODEL_ID} on {self.device} ...")
        processor = ViltProcessor.from_pretrained(MODEL_ID)
        model = ViltForQuestionAnswering.from_pretrained(MODEL_ID).to(self.device)
        model.eval()

        records = _load_vqav2_records(self.n_instances)
        use_amp = self.device in ("cuda", "mps")
        boxes = _build_grid_boxes(IMG_SIZE, IMG_SIZE)

        # Precompute spatial patch lookup map (H, W) with values 0..11 for ultra-fast vectorized masking
        patch_map = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.int32)
        for pid, (y0, y1, x0, x1) in enumerate(boxes):
            patch_map[y0:y1, x0:x1] = pid

        # ViLT image normalization: pixel in [0,1] -> (x - 0.5) / 0.5
        self.instances = []
        for out_idx, rec in enumerate(records):
            img = rec["image"].resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
            q = rec["question"]
            words = q.split()
            segments = _make_segments(len(words), N_TXT)

            # Determine unmasked model top answer A*
            orig_chw = (np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
            blur_img = img.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))
            blur_chw = (np.array(blur_img, dtype=np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.5

            # Pre-tokenize all 2^4 = 16 question variants once!
            idx_txt = np.arange(1 << N_TXT, dtype=np.uint32)
            bits_txt = ((idx_txt[:, None] >> np.arange(N_TXT, dtype=np.uint32)) & 1).astype(np.uint8)
            q_variants = [_mask_question(words, row, segments) for row in bits_txt]
            tok_all = processor.tokenizer(q_variants, return_tensors="pt", padding=True, truncation=True)
            input_ids_16 = tok_all["input_ids"].to(self.device)
            attn_mask_16 = tok_all["attention_mask"].to(self.device)
            token_type_16 = tok_all["token_type_ids"].to(self.device)

            # Score unmasked (all-1s -> text index 15)
            with torch.inference_mode():
                pv0 = torch.from_numpy(orig_chw[None]).to(self.device)
                pm0 = torch.ones((1, IMG_SIZE, IMG_SIZE), dtype=torch.long, device=self.device)
                z0 = model(
                    input_ids=input_ids_16[15:16],
                    attention_mask=attn_mask_16[15:16],
                    token_type_ids=token_type_16[15:16],
                    pixel_values=pv0,
                    pixel_mask=pm0,
                ).logits
            top_idx = int(z0.argmax(dim=-1).item())
            top_ans = str(model.config.id2label[top_idx])

            orig_t = torch.from_numpy(orig_chw).to(self.device)
            blur_t = torch.from_numpy(blur_chw).to(self.device)
            pmap_t = torch.from_numpy(patch_map).to(self.device)
            txt_w = (1 << np.arange(N_TXT, dtype=np.int64))

            def make_eval(o_t, b_t, ids16, am16, tt16, ans_i: int):
                def evaluate_fn(masks: np.ndarray) -> dict[str, np.ndarray]:
                    masks = np.asarray(masks, dtype=np.int64)
                    n_rows = len(masks)
                    probs = np.empty(n_rows, dtype=np.float32)
                    logodds = np.empty(n_rows, dtype=np.float32)
                    for s in range(0, n_rows, self.batch_size):
                        mb = masks[s : s + self.batch_size]
                        bs = len(mb)
                        img_m = torch.from_numpy(mb[:, :N_IMG].astype(np.float32)).to(self.device)  # (B, 12)
                        # Vectorized spatial mask (B, 1, H, W) directly on GPU!
                        spatial = img_m[:, pmap_t].unsqueeze(1)
                        pv = spatial * o_t.unsqueeze(0) + (1.0 - spatial) * b_t.unsqueeze(0)
                        pm = torch.ones((bs, IMG_SIZE, IMG_SIZE), dtype=torch.long, device=self.device)
                        t_idx = torch.from_numpy((mb[:, N_IMG:] * txt_w).sum(axis=1)).to(self.device)
                        with torch.inference_mode():
                            if use_amp:
                                with torch.autocast(device_type=self.device, dtype=torch.float16):
                                    z = model(
                                        input_ids=ids16[t_idx],
                                        attention_mask=am16[t_idx],
                                        token_type_ids=tt16[t_idx],
                                        pixel_values=pv,
                                        pixel_mask=pm,
                                    ).logits.float().cpu().numpy()
                            else:
                                z = model(
                                    input_ids=ids16[t_idx],
                                    attention_mask=am16[t_idx],
                                    token_type_ids=tt16[t_idx],
                                    pixel_values=pv,
                                    pixel_mask=pm,
                                ).logits.cpu().numpy()
                        p, lo = logits_to_prob_and_logodds(z, ans_i)
                        probs[s : s + bs] = p
                        logodds[s : s + bs] = lo
                    return {"prob": probs, "logit": logodds}

                return evaluate_fn

            self.instances.append(
                TaskInstance(
                    name=f"{self.name}_{out_idx:03d}",
                    n=16,
                    evaluate_fn=make_eval(orig_t, blur_t, input_ids_16, attn_mask_16, token_type_16, top_idx),
                    metadata={
                        "question": q,
                        "model_answer": top_ans,
                        "answer_idx": top_idx,
                        "segments": [" ".join(words[j] for j in seg) for seg in segments],
                    },
                )
            )
