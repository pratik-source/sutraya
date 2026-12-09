
"""
SHIE - Sample-Level CLAHE Impact Analysis

Compares the existing INTER_AREA baseline predictions against
inference-time CLAHE predictions on the IAM validation split.

This is an analysis-only experiment:
- No model is loaded.
- No training is performed.
- No checkpoint is modified.
- The test split is not accessed.
"""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = (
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
    / "clahe_impact"
)

EXPECTED_SAMPLES = 976
TOLERANCE = 1e-12

REQUIRED_COLUMNS = {
    "sample_id",
    "reference",
    "baseline_prediction",
    "clahe_prediction",
    "baseline_cer",
    "clahe_cer",
    "baseline_wer",
    "clahe_wer",
    "prediction_changed",
}


def classify_change(baseline, clahe):
    """Classify whether an error rate improved, degraded or stayed equal."""

    difference = clahe - baseline

    if difference < -TOLERANCE:
        return "improved"

    if difference > TOLERANCE:
        return "degraded"

    return "unchanged"


def levenshtein_alignment(reference, prediction):
    """
    Return deterministic Levenshtein alignment operations.

    Operation types:
        match
        substitution
        deletion
        insertion

    Tie-breaking priority:
        1. Diagonal match/substitution
        2. Deletion
        3. Insertion

    This alignment is used for diagnostic counts. It does not
    replace the aggregate CER/WER evaluator.
    """

    rows = len(reference) + 1
    cols = len(prediction) + 1

    dp = [
        [0] * cols
        for _ in range(rows)
    ]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    # Build the edit-distance matrix.
    for i in range(1, rows):
        for j in range(1, cols):

            substitution_cost = (
                0
                if reference[i - 1] == prediction[j - 1]
                else 1
            )

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + substitution_cost,
            )

    # Backtrack to recover the alignment.
    operations = []

    i = len(reference)
    j = len(prediction)

    while i > 0 or j > 0:

        # Prefer diagonal match/substitution when optimal.
        if i > 0 and j > 0:

            cost = (
                0
                if reference[i - 1] == prediction[j - 1]
                else 1
            )

            if dp[i][j] == dp[i - 1][j - 1] + cost:

                if cost == 0:
                    operations.append({
                        "type": "match",
                        "reference": reference[i - 1],
                        "prediction": prediction[j - 1],
                    })
                else:
                    operations.append({
                        "type": "substitution",
                        "reference": reference[i - 1],
                        "prediction": prediction[j - 1],
                    })

                i -= 1
                j -= 1
                continue

        # Reference character was deleted.
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:

            operations.append({
                "type": "deletion",
                "reference": reference[i - 1],
                "prediction": "",
            })

            i -= 1
            continue

        # Extra predicted character was inserted.
        if j > 0:

            operations.append({
                "type": "insertion",
                "reference": "",
                "prediction": prediction[j - 1],
            })

            j -= 1
            continue

        raise RuntimeError("Could not reconstruct edit alignment.")

    operations.reverse()

    return operations


def analyse_alignment(reference, prediction):
    """Count character-level edit operations and substitutions."""

    operations = levenshtein_alignment(
        reference,
        prediction,
    )

    counts = Counter()
    substitutions = Counter()

    for operation in operations:

        operation_type = operation["type"]

        if operation_type == "match":
            continue

        counts[operation_type] += 1

        if operation_type == "substitution":

            pair = (
                operation["reference"],
                operation["prediction"],
            )

            substitutions[pair] += 1

    return counts, substitutions


def parse_boolean(value):
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def write_csv(path, rows, fieldnames):
    """Write dictionaries to a CSV file."""

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    print("\n========== SHIE CLAHE IMPACT ANALYSIS ==========\n")

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Prediction comparison CSV not found: {INPUT_CSV}"
        )

    with INPUT_CSV.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        reader = csv.DictReader(file)

        actual_columns = set(reader.fieldnames or [])

        missing_columns = REQUIRED_COLUMNS - actual_columns

        if missing_columns:
            raise ValueError(
                f"Missing CSV columns: {sorted(missing_columns)}"
            )

        data = list(reader)

    if len(data) != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} samples, "
            f"but found {len(data)}."
        )

    print(f"Input samples: {len(data)}")
    print("CSV schema validation: successful")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 2. Initialize analysis counters
    # --------------------------------------------------

    cer_categories = Counter()
    wer_categories = Counter()

    prediction_changed_count = 0

    baseline_char_errors = Counter()
    clahe_char_errors = Counter()

    baseline_confusions = Counter()
    clahe_confusions = Counter()

    sample_results = []

    # --------------------------------------------------
    # 3. Analyse every validation sample
    # --------------------------------------------------

    for row in data:

        sample_id = row["sample_id"]

        reference = row["reference"]
        baseline_prediction = row["baseline_prediction"]
        clahe_prediction = row["clahe_prediction"]

        baseline_cer = float(row["baseline_cer"])
        clahe_cer = float(row["clahe_cer"])

        baseline_wer = float(row["baseline_wer"])
        clahe_wer = float(row["clahe_wer"])

        prediction_changed = parse_boolean(
            row["prediction_changed"]
        )

        cer_category = classify_change(
            baseline_cer,
            clahe_cer,
        )

        wer_category = classify_change(
            baseline_wer,
            clahe_wer,
        )

        cer_categories[cer_category] += 1
        wer_categories[wer_category] += 1

        if prediction_changed:
            prediction_changed_count += 1

        # Character-level alignment for baseline.
        baseline_counts, baseline_pairs = analyse_alignment(
            reference,
            baseline_prediction,
        )

        # Character-level alignment for CLAHE.
        clahe_counts, clahe_pairs = analyse_alignment(
            reference,
            clahe_prediction,
        )

        baseline_char_errors.update(baseline_counts)
        clahe_char_errors.update(clahe_counts)

        baseline_confusions.update(baseline_pairs)
        clahe_confusions.update(clahe_pairs)

        sample_results.append({
            "sample_id": sample_id,
            "reference": reference,
            "baseline_prediction": baseline_prediction,
            "clahe_prediction": clahe_prediction,
            "baseline_cer": baseline_cer,
            "clahe_cer": clahe_cer,
            "cer_delta": clahe_cer - baseline_cer,
            "cer_category": cer_category,
            "baseline_wer": baseline_wer,
            "clahe_wer": clahe_wer,
            "wer_delta": clahe_wer - baseline_wer,
            "wer_category": wer_category,
            "prediction_changed": prediction_changed,
        })

    # --------------------------------------------------
    # 4. Calculate sample-level statistics
    # --------------------------------------------------

    baseline_cers = [
        row["baseline_cer"]
        for row in sample_results
    ]

    clahe_cers = [
        row["clahe_cer"]
        for row in sample_results
    ]

    baseline_wers = [
        row["baseline_wer"]
        for row in sample_results
    ]

    clahe_wers = [
        row["clahe_wer"]
        for row in sample_results
    ]

    cer_deltas = [
        row["cer_delta"]
        for row in sample_results
    ]

    wer_deltas = [
        row["wer_delta"]
        for row in sample_results
    ]

    # --------------------------------------------------
    # 5. Compare character confusion pairs
    # --------------------------------------------------

    all_pairs = (
        set(baseline_confusions)
        | set(clahe_confusions)
    )

    confusion_results = []

    for reference_char, predicted_char in all_pairs:

        baseline_count = baseline_confusions.get(
            (reference_char, predicted_char),
            0,
        )

        clahe_count = clahe_confusions.get(
            (reference_char, predicted_char),
            0,
        )

        confusion_results.append({
            "reference_character": reference_char,
            "predicted_character": predicted_char,
            "baseline_count": baseline_count,
            "clahe_count": clahe_count,
            "count_change": clahe_count - baseline_count,
        })

    confusion_results.sort(
        key=lambda row: (
            row["clahe_count"],
            row["baseline_count"],
        ),
        reverse=True,
    )

    # --------------------------------------------------
    # 6. Build summary
    # --------------------------------------------------

    summary = {
        "experiment": "SHIE Sample-Level CLAHE Impact Analysis",
        "dataset_split": "validation",
        "test_split_accessed": False,
        "training_performed": False,
        "checkpoint_modified": False,
        "input_samples": len(data),

        "cer_categories": {
            category: cer_categories.get(category, 0)
            for category in (
                "improved",
                "degraded",
                "unchanged",
            )
        },

        "wer_categories": {
            category: wer_categories.get(category, 0)
            for category in (
                "improved",
                "degraded",
                "unchanged",
            )
        },

        "predictions_changed": prediction_changed_count,
        "predictions_unchanged": (
            len(data) - prediction_changed_count
        ),

        "sample_level_metrics": {
            "mean_baseline_cer": mean(baseline_cers),
            "mean_clahe_cer": mean(clahe_cers),
            "mean_cer_delta": mean(cer_deltas),
            "median_cer_delta": median(cer_deltas),

            "mean_baseline_wer": mean(baseline_wers),
            "mean_clahe_wer": mean(clahe_wers),
            "mean_wer_delta": mean(wer_deltas),
            "median_wer_delta": median(wer_deltas),
        },

        "character_edit_operations": {
            "baseline": dict(baseline_char_errors),
            "clahe": dict(clahe_char_errors),
        },

        "alignment_method": {
            "algorithm": "Levenshtein dynamic programming",
            "tie_breaking": [
                "diagonal match or substitution",
                "deletion",
                "insertion",
            ],
            "purpose": "diagnostic character-level analysis",
        },

        "output_directory": str(
            OUTPUT_DIR.relative_to(PROJECT_ROOT)
        ),
    }

    # --------------------------------------------------
    # 7. Save output files
    # --------------------------------------------------

    write_csv(
        OUTPUT_DIR / "sample_level_analysis.csv",
        sample_results,
        list(sample_results[0].keys()),
    )

    write_csv(
        OUTPUT_DIR / "character_confusion_comparison.csv",
        confusion_results,
        [
            "reference_character",
            "predicted_character",
            "baseline_count",
            "clahe_count",
            "count_change",
        ],
    )

    with (
        OUTPUT_DIR / "summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # 8. Display results
    # --------------------------------------------------

    print("\n========== CER SAMPLE CLASSIFICATION ==========")

    for category in ("improved", "degraded", "unchanged"):
        print(
            f"{category.capitalize():12}: "
            f"{cer_categories.get(category, 0)}"
        )

    print("\n========== WER SAMPLE CLASSIFICATION ==========")

    for category in ("improved", "degraded", "unchanged"):
        print(
            f"{category.capitalize():12}: "
            f"{wer_categories.get(category, 0)}"
        )

    print("\n========== PREDICTION CHANGES ==========")

    print(f"Changed:   {prediction_changed_count}")
    print(
        f"Unchanged: "
        f"{len(data) - prediction_changed_count}"
    )

    print("\n========== MEAN SAMPLE-LEVEL METRICS ==========")

    print(
        f"Baseline mean CER: "
        f"{mean(baseline_cers) * 100:.4f}%"
    )

    print(
        f"CLAHE mean CER:    "
        f"{mean(clahe_cers) * 100:.4f}%"
    )

    print(
        f"Mean CER change:   "
        f"{mean(cer_deltas) * 100:+.4f} percentage points"
    )

    print(
        f"Mean WER change:   "
        f"{mean(wer_deltas) * 100:+.4f} percentage points"
    )

    print("\n========== CHARACTER EDIT OPERATIONS ==========")

    print("Baseline:", dict(baseline_char_errors))
    print("CLAHE:   ", dict(clahe_char_errors))

    print("\n========== TOP CLAHE CONFUSION PAIRS ==========")

    for item in confusion_results[:15]:

        print(
            f"{repr(item['reference_character'])} -> "
            f"{repr(item['predicted_character'])}: "
            f"baseline={item['baseline_count']}, "
            f"CLAHE={item['clahe_count']}, "
            f"change={item['count_change']:+d}"
        )

    print("\n========== OUTPUT FILES ==========")

    print(
        OUTPUT_DIR / "sample_level_analysis.csv"
    )

    print(
        OUTPUT_DIR / "character_confusion_comparison.csv"
    )

    print(
        OUTPUT_DIR / "summary.json"
    )

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
