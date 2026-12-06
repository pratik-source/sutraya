"""
SHIE CLAHE Validation Experiment

Run from the SUTRAYA project root:
    python -m src.shie.evaluate_clahe

Compares the existing best SHIE checkpoint on:
    1. Original IAMDataset preprocessing (INTER_AREA)
    2. The same INTER_AREA images with CLAHE applied

No training, checkpoint modification, vocabulary modification, or test-set
access is performed.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.shie.config import PROJECT_ROOT, load_config
from src.shie.dataset import IAMDataset, collate_iam_batch
from src.shie.bucket_sampler import WidthBucketBatchSampler
from src.shie.model import SHIEModel
from src.shie.decoder import CTCDecoder
from src.shie.evaluator import SHIEEvaluator


CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "shie" / "best_model.pth"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "shie" / "clahe_validation"


class CLAHEValidationDataset(Dataset):
    """
    Wrap IAMDataset and enhance its already resized grayscale image.

    IAMDataset first applies INTER_AREA and normalizes pixels to [0, 1],
    where white=1 and dark ink=0. We restore uint8 grayscale, apply the exact
    CLAHE settings used in preprocessing_comparison.py, then normalize again.

    All labels, widths, sample IDs, and CTC input lengths remain unchanged.
    """

    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        # WidthBucketBatchSampler reads annotation metadata from .data.
        self.data = base_dataset.data

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        item = self.base_dataset[index]

        image_tensor = item["image"]
        image_uint8 = np.rint(
            image_tensor.squeeze(0).numpy() * 255.0
        ).clip(0, 255).astype(np.uint8)

        enhanced = self.clahe.apply(image_uint8)

        item = dict(item)
        item["image"] = torch.from_numpy(
            enhanced.astype(np.float32) / 255.0
        ).unsqueeze(0)

        return item


def resolve_device(config):
    requested = config["hardware"]["device"]

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Configuration requests CUDA, but torch.cuda.is_available() "
                "is False. Check the PyTorch CUDA installation."
            )
        return torch.device("cuda")

    if requested == "cpu":
        return torch.device("cpu")

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def create_validation_loader(dataset, config):
    sampler = WidthBucketBatchSampler(
        dataset=dataset,
        batch_size=config["training"]["batch_size"],
        bucket_size_multiplier=50,
        shuffle=False,
        drop_last=False,
    )

    return DataLoader(
        dataset=dataset,
        batch_sampler=sampler,
        num_workers=config["hardware"]["num_workers"],
        pin_memory=(
            bool(config["hardware"]["pin_memory"])
            and torch.cuda.is_available()
        ),
        collate_fn=collate_iam_batch,
    )


def load_model(config, device):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Best checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = SHIEModel(
        num_classes=config["model"]["num_classes"]
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, int(checkpoint.get("epoch", -1))


@torch.inference_mode()
def predict_dataset(model, loader, decoder, device, label):
    sample_ids = []
    references = []
    predictions = []

    total_batches = len(loader)

    for batch_index, batch in enumerate(loader, start=1):
        images = batch["images"].to(
            device,
            non_blocking=(device.type == "cuda"),
        )
        input_lengths = batch["input_lengths"]

        logits = model(
            images,
            input_lengths=input_lengths
        )
        batch_predictions = decoder.decode_batch(
            logits,
            input_lengths=input_lengths,
        )

        sample_ids.extend(batch["sample_ids"])
        references.extend(batch["texts"])
        predictions.extend(batch_predictions)

        if batch_index % 50 == 0 or batch_index == total_batches:
            print(
                f"{label}: {batch_index}/{total_batches} batches "
                f"({len(sample_ids)} samples)"
            )

    return sample_ids, references, predictions


def evaluate_predictions(references, predictions):
    cer = SHIEEvaluator.evaluate_cer_dataset(
        references,
        predictions,
    )
    wer = SHIEEvaluator.evaluate_wer_dataset(
        references,
        predictions,
    )

    return {
        "samples": len(references),
        "cer": cer["error_rate"],
        "wer": wer["error_rate"],
        "reference_characters": cer["reference_units"],
        "reference_words": wer["reference_units"],
        "character_substitutions": cer["substitutions"],
        "character_deletions": cer["deletions"],
        "character_insertions": cer["insertions"],
        "character_total_errors": cer["total_errors"],
        "word_substitutions": wer["substitutions"],
        "word_deletions": wer["deletions"],
        "word_insertions": wer["insertions"],
        "word_total_errors": wer["total_errors"],
    }


def safe_rate(value):
    return None if value is None else float(value)


def main():
    print("\n========== SHIE CLAHE VALIDATION EXPERIMENT ==========\n")

    config = load_config()
    device = resolve_device(config)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print(f"Checkpoint: {CHECKPOINT_PATH}")

    # Load validation split only. The test split is never instantiated.
    baseline_dataset = IAMDataset(
        split="validation",
        config=config,
    )
    clahe_dataset = CLAHEValidationDataset(baseline_dataset)

    baseline_loader = create_validation_loader(
        baseline_dataset,
        config,
    )
    clahe_loader = create_validation_loader(
        clahe_dataset,
        config,
    )

    model, checkpoint_epoch = load_model(config, device)
    decoder = CTCDecoder()

    print(f"Loaded best checkpoint from epoch: {checkpoint_epoch}")
    print(f"Validation samples: {len(baseline_dataset)}")
    print("CLAHE: clipLimit=2.0, tileGridSize=(8, 8)")
    print("Running baseline inference...\n")

    base_ids, base_refs, base_preds = predict_dataset(
        model,
        baseline_loader,
        decoder,
        device,
        "INTER_AREA",
    )

    print("\nRunning CLAHE inference...\n")

    clahe_ids, clahe_refs, clahe_preds = predict_dataset(
        model,
        clahe_loader,
        decoder,
        device,
        "CLAHE",
    )

    # Ensure the two conditions evaluated precisely the same ordered samples.
    if base_ids != clahe_ids:
        raise RuntimeError(
            "Sample ordering differs between baseline and CLAHE runs."
        )

    if base_refs != clahe_refs:
        raise RuntimeError(
            "Reference transcriptions differ between evaluation runs."
        )

    baseline_metrics = evaluate_predictions(base_refs, base_preds)
    clahe_metrics = evaluate_predictions(clahe_refs, clahe_preds)

    comparison_rows = []

    for sample_id, reference, base_prediction, clahe_prediction in zip(
        base_ids,
        base_refs,
        base_preds,
        clahe_preds,
    ):
        comparison_rows.append({
            "sample_id": sample_id,
            "reference": reference,
            "baseline_prediction": base_prediction,
            "clahe_prediction": clahe_prediction,
            "baseline_cer": SHIEEvaluator.calculate_cer(
                reference, base_prediction
            ),
            "clahe_cer": SHIEEvaluator.calculate_cer(
                reference, clahe_prediction
            ),
            "baseline_wer": SHIEEvaluator.calculate_wer(
                reference, base_prediction
            ),
            "clahe_wer": SHIEEvaluator.calculate_wer(
                reference, clahe_prediction
            ),
            "prediction_changed": base_prediction != clahe_prediction,
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions_path = OUTPUT_DIR / "predictions_comparison.csv"
    pd.DataFrame(comparison_rows).to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    baseline_cer = baseline_metrics["cer"]
    clahe_cer = clahe_metrics["cer"]
    baseline_wer = baseline_metrics["wer"]
    clahe_wer = clahe_metrics["wer"]

    summary = {
        "experiment": "SHIE baseline INTER_AREA vs CLAHE",
        "validation_split_only": True,
        "test_split_accessed": False,
        "training_performed": False,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint_epoch,
        "device": str(device),
        "validation_samples": len(base_ids),
        "clahe_parameters": {
            "clip_limit": 2.0,
            "tile_grid_size": [8, 8],
            "operation_order": (
                "IAMDataset INTER_AREA resize -> restore uint8 grayscale "
                "-> CLAHE -> normalize to [0, 1]"
            ),
        },
        "baseline_inter_area": baseline_metrics,
        "clahe": clahe_metrics,
        "absolute_change": {
            "cer": (
                None if baseline_cer is None or clahe_cer is None
                else clahe_cer - baseline_cer
            ),
            "wer": (
                None if baseline_wer is None or clahe_wer is None
                else clahe_wer - baseline_wer
            ),
        },
        "relative_error_reduction_percent": {
            "cer": (
                None if not baseline_cer
                else (baseline_cer - clahe_cer) / baseline_cer * 100.0
            ),
            "wer": (
                None if not baseline_wer
                else (baseline_wer - clahe_wer) / baseline_wer * 100.0
            ),
        },
        "samples_with_changed_prediction": sum(
            row["prediction_changed"] for row in comparison_rows
        ),
        "predictions_csv": str(predictions_path),
        "interpretation_note": (
            "This measures the effect of applying CLAHE at inference time "
            "to a model trained with INTER_AREA preprocessing. It does not "
            "measure a model trained with CLAHE. Lower CER/WER is better. "
            "The original training-time preprocessing remains unchanged."
        ),
    }

    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== RESULTS ==========")
    print(
        f"INTER_AREA | CER: {baseline_cer:.6%} | "
        f"WER: {baseline_wer:.6%}"
    )
    print(
        f"CLAHE      | CER: {clahe_cer:.6%} | "
        f"WER: {clahe_wer:.6%}"
    )

    if baseline_cer is not None and clahe_cer is not None:
        difference = (clahe_cer - baseline_cer) * 100
        print(f"CER absolute change: {difference:+.4f} percentage points")

    print(
        "Predictions changed: "
        f"{summary['samples_with_changed_prediction']}/{len(base_ids)}"
    )
    print(f"\nPredictions: {predictions_path}")
    print(f"Summary:     {summary_path}")
    print("\nSHIE CLAHE validation experiment completed.")


if __name__ == "__main__":
    main()
