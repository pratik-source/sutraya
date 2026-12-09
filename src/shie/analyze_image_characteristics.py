
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.shie.config import (
    PROJECT_ROOT,
    load_config,
    resolve_project_path,
)


# ============================================================
# EXPERIMENT 21
# ORIGINAL IMAGE CHARACTERISTICS AND RECOGNITION DIFFICULTY
# ============================================================

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "shie"
    / "clahe_validation"
    / "predictions_comparison.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "shie"
    / "image_characteristics"
)

FEATURE_COLUMNS = [
    "original_width",
    "original_height",
    "aspect_ratio",
    "mean_brightness",
    "grayscale_std",
    "intensity_range_p95_p5",
    "dark_pixel_ratio_128",
    "dark_pixel_ratio_200",
    "otsu_ink_ratio",
]


def load_validation_annotations():
    """Load only the validation annotations."""

    config = load_config()

    validation_csv = resolve_project_path(
        config["dataset"]["validation_csv"]
    )

    if not validation_csv.is_file():
        raise FileNotFoundError(validation_csv)

    annotations = pd.read_csv(validation_csv)

    required_columns = {
        "sample_id",
        "image_path",
        "text",
        "width",
        "height",
    }

    missing = required_columns - set(annotations.columns)

    if missing:
        raise ValueError(
            f"Validation CSV is missing columns: {sorted(missing)}"
        )

    if annotations["sample_id"].duplicated().any():
        raise ValueError(
            "Duplicate sample_id values found in validation annotations."
        )

    return annotations


def load_prediction_results():
    """Load previously generated validation predictions."""

    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(PREDICTIONS_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required_columns = {
        "sample_id",
        "reference",
        "baseline_prediction",
        "baseline_cer",
        "baseline_wer",
    }

    missing = required_columns - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Prediction CSV is missing columns: {sorted(missing)}"
        )

    if predictions["sample_id"].duplicated().any():
        raise ValueError(
            "Duplicate sample_id values found in prediction results."
        )

    return predictions


def calculate_image_features(image_path):
    """
    Calculate visual characteristics from the original grayscale image.

    No resizing, CLAHE, threshold preprocessing, or model inference
    is performed on the image used for feature measurement.
    """

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    height, width = image.shape

    if height <= 0 or width <= 0:
        raise ValueError(
            f"Invalid image dimensions: {image_path}"
        )

    image_float = image.astype(np.float32)

    # --------------------------------------------------------
    # Basic dimensions
    # --------------------------------------------------------

    aspect_ratio = width / height

    # --------------------------------------------------------
    # Grayscale intensity characteristics
    # --------------------------------------------------------

    mean_brightness = float(np.mean(image_float))

    grayscale_std = float(np.std(image_float))

    percentile_5 = float(np.percentile(image_float, 5))
    percentile_95 = float(np.percentile(image_float, 95))

    intensity_range = percentile_95 - percentile_5

    # --------------------------------------------------------
    # Dark pixel proportions
    # --------------------------------------------------------

    dark_ratio_128 = float(
        np.mean(image < 128)
    )

    dark_ratio_200 = float(
        np.mean(image < 200)
    )

    # --------------------------------------------------------
    # Otsu-based approximate foreground proportion
    # --------------------------------------------------------

    otsu_threshold, _ = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    otsu_ink_ratio = float(
        np.mean(image <= otsu_threshold)
    )

    return {
        "original_width": int(width),
        "original_height": int(height),
        "aspect_ratio": float(aspect_ratio),
        "mean_brightness": mean_brightness,
        "grayscale_std": grayscale_std,
        "intensity_range_p95_p5": float(intensity_range),
        "dark_pixel_ratio_128": dark_ratio_128,
        "dark_pixel_ratio_200": dark_ratio_200,
        "otsu_threshold": float(otsu_threshold),
        "otsu_ink_ratio": otsu_ink_ratio,
    }


def build_image_analysis(annotations, predictions):
    """Join annotations and predictions, then inspect original images."""

    print("\nJoining validation annotations and predictions...")

    annotation_ids = set(annotations["sample_id"].astype(str))
    prediction_ids = set(predictions["sample_id"].astype(str))

    missing_predictions = annotation_ids - prediction_ids
    missing_annotations = prediction_ids - annotation_ids

    if missing_predictions or missing_annotations:
        raise ValueError(
            "Validation sample ID mismatch.\n"
            f"Missing predictions: {len(missing_predictions)}\n"
            f"Missing annotations: {len(missing_annotations)}"
        )

    merged = annotations.merge(
        predictions[
            [
                "sample_id",
                "reference",
                "baseline_prediction",
                "baseline_cer",
                "baseline_wer",
            ]
        ],
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(annotations):
        raise ValueError(
            "Unexpected sample count after merging."
        )

    print(f"Matched validation samples: {len(merged)}")

    records = []
    dimension_mismatches = []

    print("\nExtracting original image characteristics...")

    for index, row in merged.iterrows():

        sample_id = str(row["sample_id"])

        image_path = resolve_project_path(
            row["image_path"]
        )

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image missing for {sample_id}: {image_path}"
            )

        features = calculate_image_features(image_path)

        # Confirm exported metadata matches the actual image.
        annotation_width = int(row["width"])
        annotation_height = int(row["height"])

        if (
            features["original_width"] != annotation_width
            or features["original_height"] != annotation_height
        ):
            dimension_mismatches.append(sample_id)

        record = {
            "sample_id": sample_id,
            "reference": str(row["reference"]),
            "baseline_prediction": str(
                row["baseline_prediction"]
            ),
            "baseline_cer": float(row["baseline_cer"]),
            "baseline_wer": float(row["baseline_wer"]),
            "reference_chars": len(str(row["reference"])),
            "reference_words": len(
                str(row["reference"]).split()
            ),
            "annotation_width": annotation_width,
            "annotation_height": annotation_height,
            "image_path": str(row["image_path"]),
            **features,
        }

        records.append(record)

        if (len(records) % 100) == 0:
            print(
                f"Processed {len(records)}/{len(merged)} images..."
            )

    analysis = pd.DataFrame(records)

    if analysis[FEATURE_COLUMNS].isnull().any().any():
        raise ValueError(
            "Missing image feature values detected."
        )

    return analysis, dimension_mismatches


def calculate_feature_correlations(analysis):
    """
    Calculate Spearman rank correlations between image features
    and baseline recognition error rates.
    """

    results = []

    targets = [
        "baseline_cer",
        "baseline_wer",
    ]

    for feature in FEATURE_COLUMNS:

        for target in targets:

            correlation = analysis[
                [feature, target]
            ].corr(method="spearman").iloc[0, 1]

            if pd.isna(correlation):
                correlation = None
            else:
                correlation = float(correlation)

            results.append({
                "feature": feature,
                "target": target,
                "spearman_correlation": correlation,
                "sample_count": len(analysis),
            })

    result_df = pd.DataFrame(results)

    result_df["absolute_correlation"] = (
        result_df["spearman_correlation"].abs()
    )

    result_df = result_df.sort_values(
        "absolute_correlation",
        ascending=False,
        na_position="last",
    )

    return result_df


def calculate_feature_quartiles(analysis):
    """
    Divide each image feature into rank-based quartiles and
    compare baseline recognition difficulty across the groups.
    """

    results = []

    for feature in FEATURE_COLUMNS:

        group_numbers = pd.qcut(
            analysis[feature].rank(method="first"),
            q=4,
            labels=False,
            duplicates="drop",
        )

        if group_numbers.isna().all():
            continue

        temporary = analysis.copy()
        temporary["feature_quartile"] = group_numbers + 1

        for quartile, group in temporary.groupby(
            "feature_quartile",
            observed=True,
        ):

            results.append({
                "feature": feature,
                "quartile": int(quartile),
                "samples": int(len(group)),
                "feature_mean": float(group[feature].mean()),
                "feature_median": float(group[feature].median()),
                "mean_baseline_cer": float(
                    group["baseline_cer"].mean()
                ),
                "median_baseline_cer": float(
                    group["baseline_cer"].median()
                ),
                "mean_baseline_wer": float(
                    group["baseline_wer"].mean()
                ),
                "median_baseline_wer": float(
                    group["baseline_wer"].median()
                ),
            })

    return pd.DataFrame(results)


def build_summary(
    analysis,
    correlations,
    quartiles,
    dimension_mismatches,
):
    """Build a machine-readable experiment summary."""

    top_correlations = []

    for _, row in correlations.head(10).iterrows():

        top_correlations.append({
            "feature": row["feature"],
            "target": row["target"],
            "spearman_correlation": row[
                "spearman_correlation"
            ],
        })

    summary = {
        "experiment": (
            "Original Image Characteristics and "
            "Recognition Difficulty Analysis"
        ),
        "split": "validation",
        "samples_analyzed": int(len(analysis)),
        "test_split_accessed": False,
        "model_loaded": False,
        "inference_performed": False,
        "training_performed": False,
        "image_preprocessing_performed": False,
        "image_features": FEATURE_COLUMNS,
        "dimension_metadata_mismatches": int(
            len(dimension_mismatches)
        ),
        "dimension_mismatch_sample_ids": dimension_mismatches,
        "baseline_mean_sample_cer": float(
            analysis["baseline_cer"].mean()
        ),
        "baseline_median_sample_cer": float(
            analysis["baseline_cer"].median()
        ),
        "baseline_mean_sample_wer": float(
            analysis["baseline_wer"].mean()
        ),
        "baseline_median_sample_wer": float(
            analysis["baseline_wer"].median()
        ),
        "spearman_correlations": top_correlations,
        "quartile_groups_generated": int(len(quartiles)),
        "interpretation_note": (
            "Spearman correlations and quartile comparisons describe "
            "associations. They do not establish causal relationships. "
            "CER and WER are existing per-sample baseline metrics."
        ),
    }

    return summary


def main():

    print("\n" + "=" * 65)
    print("SHIE EXPERIMENT 21")
    print("ORIGINAL IMAGE CHARACTERISTICS ANALYSIS")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    annotations = load_validation_annotations()
    predictions = load_prediction_results()

    print(f"\nValidation annotations: {len(annotations)}")
    print(f"Prediction records: {len(predictions)}")

    analysis, dimension_mismatches = build_image_analysis(
        annotations,
        predictions,
    )

    correlations = calculate_feature_correlations(
        analysis
    )

    quartiles = calculate_feature_quartiles(
        analysis
    )

    summary = build_summary(
        analysis,
        correlations,
        quartiles,
        dimension_mismatches,
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    analysis_path = (
        OUTPUT_DIR / "image_characteristics_analysis.csv"
    )

    correlation_path = (
        OUTPUT_DIR / "feature_correlations.csv"
    )

    quartile_path = (
        OUTPUT_DIR / "feature_quartile_analysis.csv"
    )

    summary_path = (
        OUTPUT_DIR / "summary.json"
    )

    analysis.to_csv(
        analysis_path,
        index=False,
    )

    correlations.to_csv(
        correlation_path,
        index=False,
    )

    quartiles.to_csv(
        quartile_path,
        index=False,
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXPERIMENT 21 COMPLETED")
    print("=" * 65)

    print(f"\nSamples analyzed: {len(analysis)}")

    print(
        "Image dimension metadata mismatches:",
        len(dimension_mismatches),
    )

    print("\nBASELINE RECOGNITION METRICS")
    print("-" * 65)

    print(
        f"Mean sample CER: "
        f"{analysis['baseline_cer'].mean() * 100:.4f}%"
    )

    print(
        f"Median sample CER: "
        f"{analysis['baseline_cer'].median() * 100:.4f}%"
    )

    print(
        f"Mean sample WER: "
        f"{analysis['baseline_wer'].mean() * 100:.4f}%"
    )

    print(
        f"Median sample WER: "
        f"{analysis['baseline_wer'].median() * 100:.4f}%"
    )

    print("\nTOP FEATURE CORRELATIONS")
    print("-" * 65)

    print(
        correlations[
            [
                "feature",
                "target",
                "spearman_correlation",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nOUTPUT FILES")
    print("-" * 65)

    print(analysis_path)
    print(correlation_path)
    print(quartile_path)
    print(summary_path)

    print("\nNo model inference or training was performed.")
    print("The test split was not accessed.")

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
