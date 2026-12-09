
import csv
import json
import statistics
from pathlib import Path


# ---------------------------------------------------------
# Paths and experiment configuration
# ---------------------------------------------------------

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
    / "validation_difficulty"
)

EXPECTED_SAMPLES = 976
TOLERANCE = 1e-12

CER_DIFFICULTY_BANDS = [
    ("Exact", 0.0, 0.0),
    ("Very low", 0.0, 0.05),
    ("Low", 0.05, 0.10),
    ("Moderate", 0.10, 0.20),
    ("High", 0.20, float("inf")),
]


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------

def classify_change(baseline, clahe):
    difference = clahe - baseline

    if difference < -TOLERANCE:
        return "improved"

    if difference > TOLERANCE:
        return "degraded"

    return "unchanged"


def classify_difficulty(baseline_cer):
    if baseline_cer == 0:
        return "Exact"

    for label, lower, upper in CER_DIFFICULTY_BANDS[1:]:
        if lower < baseline_cer <= upper:
            return label

    return "High"


def assign_length_quartiles(rows):
    """
    Assign approximately equal-sized groups using reference length.

    Sorting by sample_id as a secondary key makes assignment
    deterministic when multiple samples have the same length.
    """

    ordered = sorted(
        rows,
        key=lambda row: (
            row["reference_chars"],
            row["sample_id"],
        ),
    )

    total = len(ordered)

    for index, row in enumerate(ordered):
        quartile_index = min(3, (index * 4) // total)
        row["length_quartile"] = f"Q{quartile_index + 1}"


def mean(values):
    return statistics.mean(values) if values else 0.0


def median(values):
    return statistics.median(values) if values else 0.0


# ---------------------------------------------------------
# Group analysis
# ---------------------------------------------------------

def analyze_group(rows, group_name, group_value):
    if not rows:
        return {
            "group": group_name,
            "value": group_value,
            "sample_count": 0,
        }

    baseline_cer = [row["baseline_cer"] for row in rows]
    clahe_cer = [row["clahe_cer"] for row in rows]

    baseline_wer = [row["baseline_wer"] for row in rows]
    clahe_wer = [row["clahe_wer"] for row in rows]

    cer_deltas = [
        row["clahe_cer"] - row["baseline_cer"]
        for row in rows
    ]

    wer_deltas = [
        row["clahe_wer"] - row["baseline_wer"]
        for row in rows
    ]

    cer_changes = [
        row["cer_change"]
        for row in rows
    ]

    wer_changes = [
        row["wer_change"]
        for row in rows
    ]

    return {
        "group": group_name,
        "value": group_value,
        "sample_count": len(rows),

        "prediction_changed_count": sum(
            row["prediction_changed"] for row in rows
        ),

        "cer": {
            "baseline_mean": mean(baseline_cer),
            "clahe_mean": mean(clahe_cer),
            "mean_delta": mean(cer_deltas),
            "median_delta": median(cer_deltas),

            "improved": cer_changes.count("improved"),
            "degraded": cer_changes.count("degraded"),
            "unchanged": cer_changes.count("unchanged"),
        },

        "wer": {
            "baseline_mean": mean(baseline_wer),
            "clahe_mean": mean(clahe_wer),
            "mean_delta": mean(wer_deltas),
            "median_delta": median(wer_deltas),

            "improved": wer_changes.count("improved"),
            "degraded": wer_changes.count("degraded"),
            "unchanged": wer_changes.count("unchanged"),
        },
    }


def analyze_groups(rows, field, group_name, group_order):
    results = []

    for value in group_order:
        selected = [
            row for row in rows
            if row[field] == value
        ]

        results.append(
            analyze_group(
                selected,
                group_name,
                value,
            )
        )

    return results


# ---------------------------------------------------------
# Main analysis
# ---------------------------------------------------------

def main():
    print("\n========== SHIE VALIDATION DIFFICULTY ANALYSIS ==========\n")

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_CSV}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    required_columns = {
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

    rows = []

    with INPUT_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Input CSV has no header.")

        missing = required_columns - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        for source in reader:
            reference = source["reference"]

            baseline_cer = float(source["baseline_cer"])
            clahe_cer = float(source["clahe_cer"])

            baseline_wer = float(source["baseline_wer"])
            clahe_wer = float(source["clahe_wer"])

            prediction_changed = (
                str(source["prediction_changed"]).strip().lower()
                in {"true", "1", "yes"}
            )

            rows.append({
                "sample_id": source["sample_id"],
                "reference": reference,
                "baseline_prediction": source["baseline_prediction"],
                "clahe_prediction": source["clahe_prediction"],

                "reference_chars": len(reference),
                "reference_words": len(reference.split()),

                "baseline_cer": baseline_cer,
                "clahe_cer": clahe_cer,

                "baseline_wer": baseline_wer,
                "clahe_wer": clahe_wer,

                "cer_delta": clahe_cer - baseline_cer,
                "wer_delta": clahe_wer - baseline_wer,

                "cer_change": classify_change(
                    baseline_cer,
                    clahe_cer,
                ),

                "wer_change": classify_change(
                    baseline_wer,
                    clahe_wer,
                ),

                "prediction_changed": prediction_changed,

                "difficulty_band": classify_difficulty(
                    baseline_cer
                ),
            })

    if len(rows) != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} samples, "
            f"but found {len(rows)}."
        )

    if any(row["reference_chars"] == 0 for row in rows):
        raise ValueError(
            "At least one sample has an empty reference."
        )

    # Assign reference-length quartiles.
    assign_length_quartiles(rows)

    # -----------------------------------------------------
    # Analyze reference length
    # -----------------------------------------------------

    length_results = analyze_groups(
        rows,
        field="length_quartile",
        group_name="reference_length",
        group_order=["Q1", "Q2", "Q3", "Q4"],
    )

    # -----------------------------------------------------
    # Analyze baseline recognition difficulty
    # -----------------------------------------------------

    difficulty_order = [
        "Exact",
        "Very low",
        "Low",
        "Moderate",
        "High",
    ]

    difficulty_results = analyze_groups(
        rows,
        field="difficulty_band",
        group_name="baseline_difficulty",
        group_order=difficulty_order,
    )

    # -----------------------------------------------------
    # Export sample-level analysis
    # -----------------------------------------------------

    sample_csv = (
        OUTPUT_DIR
        / "sample_difficulty_analysis.csv"
    )

    output_columns = [
        "sample_id",
        "reference",
        "baseline_prediction",
        "clahe_prediction",
        "reference_chars",
        "reference_words",
        "length_quartile",
        "difficulty_band",
        "baseline_cer",
        "clahe_cer",
        "cer_delta",
        "cer_change",
        "baseline_wer",
        "clahe_wer",
        "wer_delta",
        "wer_change",
        "prediction_changed",
    ]

    with sample_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=output_columns,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow({
                column: row[column]
                for column in output_columns
            })

    # -----------------------------------------------------
    # Export summary
    # -----------------------------------------------------

    summary = {
        "experiment": (
            "SHIE Validation Difficulty and "
            "Preprocessing Impact Analysis"
        ),

        "input_file": str(INPUT_CSV.relative_to(PROJECT_ROOT)),
        "samples_analyzed": len(rows),

        "methodology": {
            "reference_length_groups": (
                "Four approximately equal-sized rank-based quartiles."
            ),

            "baseline_difficulty_groups": {
                "Exact": "CER = 0%",
                "Very low": "0% < CER <= 5%",
                "Low": "5% < CER <= 10%",
                "Moderate": "10% < CER <= 20%",
                "High": "CER > 20%",
            },

            "change_interpretation": (
                "Negative CLAHE-minus-baseline delta means improvement; "
                "positive delta means degradation."
            ),

            "metrics": (
                "Mean and median of per-sample CER/WER. "
                "These are macro-level group measurements."
            ),
        },

        "reference_length_analysis": length_results,

        "baseline_difficulty_analysis": difficulty_results,

        "safety": {
            "model_loaded": False,
            "inference_performed": False,
            "training_performed": False,
            "checkpoint_modified": False,
            "test_split_accessed": False,
        },

        "output_files": [
            str(sample_csv.relative_to(PROJECT_ROOT)),
        ],
    }

    summary_path = OUTPUT_DIR / "summary.json"

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    # -----------------------------------------------------
    # Terminal report
    # -----------------------------------------------------

    print(f"Samples analyzed: {len(rows)}")

    print("\nREFERENCE LENGTH ANALYSIS")

    for result in length_results:
        cer = result["cer"]

        print(
            f'{result["value"]}: '
            f'{result["sample_count"]} samples | '
            f'CER {cer["baseline_mean"] * 100:.4f}% -> '
            f'{cer["clahe_mean"] * 100:.4f}% | '
            f'delta {cer["mean_delta"] * 100:+.4f} pp | '
            f'improved {cer["improved"]} | '
            f'degraded {cer["degraded"]} | '
            f'unchanged {cer["unchanged"]}'
        )

    print("\nBASELINE DIFFICULTY ANALYSIS")

    for result in difficulty_results:
        cer = result["cer"]

        print(
            f'{result["value"]}: '
            f'{result["sample_count"]} samples | '
            f'CER {cer["baseline_mean"] * 100:.4f}% -> '
            f'{cer["clahe_mean"] * 100:.4f}% | '
            f'delta {cer["mean_delta"] * 100:+.4f} pp | '
            f'improved {cer["improved"]} | '
            f'degraded {cer["degraded"]} | '
            f'unchanged {cer["unchanged"]}'
        )

    print("\nOUTPUT FILES")
    print(sample_csv)
    print(summary_path)

    print("\nNo model inference or training was performed.")
    print("The test split was not accessed.")

    print("\n========== ANALYSIS COMPLETED ==========\n")


if __name__ == "__main__":
    main()
