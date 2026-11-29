"""Task 6: Movie Review Sentiment — DistilBERT (exact 16-word unmodified reviews, n = 16).

Design:
  - Deterministically selects 20 unmodified reviews with exactly 16 whitespace-delimited
    words (10 positive + 10 negative, correctly classified) from public HF datasets,
    caching metadata to artifacts/data/sentiment_exact16.json.
  - Computes exact 2-class softmax P(POSITIVE | x) and log-odds (logit_pos - logit_neg).
  - Uses DistilBERT's native '[MASK]' token and fp16 batched MPS/CUDA inference.
"""

from __future__ import annotations

import html as html_lib
import json
import re
from pathlib import Path
import numpy as np
import torch

from src.tasks.base import AttributionTask, TaskInstance
from src.truth_table import logits_to_prob_and_logodds, seed_everything

ROOT = Path(__file__).resolve().parents[2]
REVIEWS_CACHE = ROOT / "artifacts" / "data" / "sentiment_exact16.json"
MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"
MASK_TOKEN = "[MASK]"


def _clean_review(text: str) -> str:
    text = html_lib.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _build_exact16_reviews(tokenizer, model, device: str, n_instances: int, seed: int) -> list[dict]:
    """Deterministically collect balanced exact-16-word reviews from public HF datasets."""
    from datasets import load_dataset

    seed_everything(seed)
    n_pos = n_instances // 2
    n_neg = n_instances - n_pos
    pos_list: list[dict] = []
    neg_list: list[dict] = []

    # Use namespaced HF dataset IDs (required by huggingface_hub >= 2 / datasets >= 5)
    sources = [
        ("cornell-movie-review-data/rotten_tomatoes", "test", "text"),
        ("cornell-movie-review-data/rotten_tomatoes", "validation", "text"),
        ("cornell-movie-review-data/rotten_tomatoes", "train", "text"),
        ("stanfordnlp/sst2", "validation", "sentence"),
        ("stanfordnlp/sst2", "train", "sentence"),
    ]
    seen_texts: set[str] = set()

    for ds_name, split, text_col in sources:
        if len(pos_list) >= n_pos and len(neg_list) >= n_neg:
            break
        try:
            ds = load_dataset(ds_name, split=split)
        except Exception as e:
            print(f"[SentimentDistilBERT] Skipping {ds_name}/{split}: {e}")
            continue
        for row_idx, ex in enumerate(ds):
            if len(pos_list) >= n_pos and len(neg_list) >= n_neg:
                break
            text = _clean_review(ex[text_col])
            words = text.split()
            if len(words) != 16 or text in seen_texts:
                continue
            label = int(ex["label"])  # 1=positive, 0=negative
            if label == 1 and len(pos_list) >= n_pos:
                continue
            if label == 0 and len(neg_list) >= n_neg:
                continue
            # Check model predicts the true label cleanly
            enc = tokenizer([text], return_tensors="pt", truncation=True, max_length=64).to(device)
            with torch.inference_mode():
                logits = model(**enc).logits.float().cpu().numpy()
            pred = int(np.argmax(logits[0]))
            if pred != label:
                continue
            seen_texts.add(text)
            rec = {
                "source": f"{ds_name}:{split}:{row_idx}",
                "label": label,
                "text": text,
                "words": words,
                "unmasked_pos_prob": float(logits_to_prob_and_logodds(logits, 1)[0][0]),
            }
            if label == 1:
                pos_list.append(rec)
            else:
                neg_list.append(rec)

    # Interleave pos/neg deterministically
    records = []
    for i in range(max(len(pos_list), len(neg_list))):
        if i < len(pos_list):
            records.append(pos_list[i])
        if i < len(neg_list):
            records.append(neg_list[i])
    if len(records) < n_instances:
        raise RuntimeError(f"Only found {len(records)} exact-16-word reviews (needed {n_instances}).")
    return records[:n_instances]


class SentimentDistilBERTTask(AttributionTask):
    name = "sentiment_distilbert"
    display_name = "Sentiment (DistilBERT)"
    modality = "Text"
    model_name = "DistilBERT"
    elements_desc = "16 review words"
    primary_output = "prob"

    def __init__(self, n_instances: int = 20, seed: int = 42, device: str = "cpu", batch_size: int = 512):
        super().__init__(n_instances=n_instances, seed=seed, device=device)
        self.batch_size = batch_size

    def load(self) -> None:
        seed_everything(self.seed)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        print(f"[SentimentDistilBERT] Loading {MODEL_ID} on {self.device} ...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(self.device)
        model.eval()

        # Verify positive class index in model config
        pos_idx = 1
        for k, v in model.config.id2label.items():
            if "POS" in str(v).upper():
                pos_idx = int(k)
                break

        if REVIEWS_CACHE.exists():
            records = json.loads(REVIEWS_CACHE.read_text())
            if len(records) < self.n_instances:
                records = _build_exact16_reviews(tokenizer, model, self.device, self.n_instances, self.seed)
                REVIEWS_CACHE.parent.mkdir(parents=True, exist_ok=True)
                REVIEWS_CACHE.write_text(json.dumps(records, indent=2))
        else:
            records = _build_exact16_reviews(tokenizer, model, self.device, self.n_instances, self.seed)
            REVIEWS_CACHE.parent.mkdir(parents=True, exist_ok=True)
            REVIEWS_CACHE.write_text(json.dumps(records, indent=2))
            print(f"[SentimentDistilBERT] Saved {len(records)} exact-16-word reviews to {REVIEWS_CACHE}")

        use_amp = self.device in ("cuda", "mps")
        self.instances = []

        for out_idx, rec in enumerate(records[: self.n_instances]):
            words = list(rec["words"])
            assert len(words) == 16

            def make_eval(word_list: list[str], p_idx: int):
                def evaluate_fn(masks: np.ndarray) -> dict[str, np.ndarray]:
                    masks = np.asarray(masks, dtype=np.uint8)
                    n_rows = len(masks)
                    probs = np.empty(n_rows, dtype=np.float32)
                    logodds = np.empty(n_rows, dtype=np.float32)
                    for s in range(0, n_rows, self.batch_size):
                        mb = masks[s : s + self.batch_size]
                        texts = [
                            " ".join(word_list[j] if row[j] == 1 else MASK_TOKEN for j in range(16))
                            for row in mb
                        ]
                        enc = tokenizer(
                            texts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=64,
                        ).to(self.device)
                        with torch.inference_mode():
                            if use_amp:
                                with torch.autocast(device_type=self.device, dtype=torch.float16):
                                    z = model(**enc).logits.float().cpu().numpy()
                            else:
                                z = model(**enc).logits.cpu().numpy()
                        p, lo = logits_to_prob_and_logodds(z, p_idx)
                        probs[s : s + len(mb)] = p
                        logodds[s : s + len(mb)] = lo
                    return {"prob": probs, "logit": logodds}

                return evaluate_fn

            self.instances.append(
                TaskInstance(
                    name=f"{self.name}_{out_idx:03d}",
                    n=16,
                    evaluate_fn=make_eval(words, pos_idx),
                    metadata={
                        "source": rec["source"],
                        "true_label": int(rec["label"]),
                        "text": rec["text"],
                        "words": words,
                    },
                )
            )
