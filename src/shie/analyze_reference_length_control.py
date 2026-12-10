
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import rankdata, spearmanr, t


# ============================================================
# EXPERIMENT 22
# Reference-Length-Controlled Image Difficulty Analysis
# ============================================================

INPUT_PATH = Path(
    "experiments/shie/image_characteristics/"
    "image_characteristics_analysis.csv"
)

OUTPUT_DIR = Path(
    "experiments/shie/reference_length_control"
)


# Image characteristics to investigate.
# Aspect ratio is excluded because original height is constant
# and aspect ratio is therefore redundant with original width.
FEATURE_COLUMNS = [
    "original_width",
    "mean_brightness",
    "grayscale_std",
    "intensity_range_p95_p5",
    "dark_pixel_ratio_128",
    "dark_pixel_ratio_200",
    "otsu_ink_ratio",
]


# CER and WER have different reference-length denominators.
OUTCOMES = {
    "baseline_cer": "reference_chars",
    "baseline_wer": "reference_words",
}


# ============================================================
# 1. BENJAMINI-HOCHBERG FDR CORRECTION
# ============================================================

def benjamini_hochberg(p_values):
    """
    Calculate Benjamini-Hochberg adjusted p-values.

    This controls the false discovery rate across a family
    of statistical tests.
    """

    p_values = np.asarray(p_values, dtype=float)

    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.where(np.isfinite(p_values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    total_tests = len(sorted_p)

    ranks = np.arange(1, total_tests + 1)

    adjusted_sorted = (
        sorted_p * total_tests / ranks
    )

    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(
        adjusted_sorted,
        0.0,
        1.0
    )

    adjusted_valid = np.empty(total_tests)

    adjusted_valid[order] = adjusted_sorted

    adjusted[valid_indices] = adjusted_valid

    return adjusted


# ============================================================
# 2. PARTIAL SPEARMAN CORRELATION
# ============================================================

def partial_spearman(x, y, control):
    """
    Calculate partial Spearman correlation between x and y,
    controlling for one variable.

    Method:
        1. Convert all variables into average ranks.
        2. Regress ranked x against ranked control.
        3. Regress ranked y against ranked control.
        4. Correlate the two residual sequences.

    The p-value uses the conventional partial-correlation
    t approximation with n - 3 degrees of freedom.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    control = np.asarray(control, dtype=float)

    n = len(x)

    if n <= 3:
        raise ValueError(
            "At least four samples are required."
        )

    if not (
        len(x) == len(y) == len(control)
    ):
        raise ValueError(
            "Input variables must have equal lengths."
        )

    # Convert values into ranks.
    rank_x = rankdata(x, method="average")
    rank_y = rankdata(y, method="average")
    rank_control = rankdata(
        control,
        method="average"
    )

    # Design matrix: intercept + ranked control.
    design_matrix = np.column_stack([
        np.ones(n),
        rank_control
    ])

    # Remove variation associated with the control variable.
    beta_x = np.linalg.lstsq(
        design_matrix,
        rank_x,
        rcond=None
    )[0]

    beta_y = np.linalg.lstsq(
        design_matrix,
        rank_y,
        rcond=None
    )[0]

    residual_x = (
        rank_x - design_matrix @ beta_x
    )

    residual_y = (
        rank_y - design_matrix @ beta_y
    )

    # Correlation between the remaining ranked variation.
    if (
        np.std(residual_x) == 0
        or np.std(residual_y) == 0
    ):
        return np.nan, np.nan

    rho = float(
        np.corrcoef(
            residual_x,
            residual_y
        )[0, 1]
    )

    # Conventional partial-correlation significance test.
    degrees_of_freedom = n - 3

    if abs(rho) >= 1.0:
        p_value = 0.0

    else:
        t_statistic = (
            rho
            * np.sqrt(
                degrees_of_freedom
                / (1.0 - rho ** 2)
            )
        )

        p_value = float(
            2 * t.sf(
                abs(t_statistic),
                degrees_of_freedom
            )
        )

    return rho, p_value


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_and_validate_data():

    print("\nLoading Experiment 21 data...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "sample_id",
        "reference",
        "reference_chars",
        "reference_words",
        "baseline_cer",
        "baseline_wer",
        *FEATURE_COLUMNS,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError(
            "Input dataset is empty."
        )

    if df["sample_id"].duplicated().any():
        raise ValueError(
            "Duplicate sample IDs detected."
        )

    if not df["sample_id"].astype(str).str.startswith(
        "validation_"
    ).all():
        raise ValueError(
            "Unexpected sample IDs detected. "
            "This experiment must use validation data only."
        )

    # Convert numerical columns safely.
    numeric_columns = [
        "reference_chars",
        "reference_words",
        "baseline_cer",
        "baseline_wer",
        *FEATURE_COLUMNS,
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Verify that no required values are missing.
    checked_columns = [
        "sample_id",
        "reference",
        *numeric_columns,
    ]

    if df[checked_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in required columns."
        )

    # Verify reference character counts.
    actual_chars = (
        df["reference"]
        .astype(str)
        .str.len()
    )

    if not np.array_equal(
        actual_chars.to_numpy(),
        df["reference_chars"].to_numpy()
    ):
        raise ValueError(
            "Reference character count mismatch."
        )

    # Verify reference word counts.
    actual_words = (
        df["reference"]
        .astype(str)
        .str.split()
        .str.len()
    )

    if not np.array_equal(
        actual_words.to_numpy(),
        df["reference_words"].to_numpy()
    ):
        raise ValueError(
            "Reference word count mismatch."
        )

    if (df["reference_chars"] <= 0).any():
        raise ValueError(
            "Non-positive reference character count."
        )

    if (df["reference_words"] <= 0).any():
        raise ValueError(
            "Non-positive reference word count."
        )

    if not np.isfinite(
        df[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite numerical values detected."
        )

    # CER and WER are non-negative error rates.
    # They may exceed 1.0 when the total number of
    # edit operations exceeds the reference length.

    if (df["baseline_cer"] < 0).any():
        raise ValueError(
            "Negative CER values detected."
        )

    if (df["baseline_wer"] < 0).any():
        raise ValueError(
            "Negative WER values detected."
        )

    print(f"Validation records: {len(df)}")
    print("Duplicate sample IDs: 0")
    print("Missing required values: 0")
    print("Reference character counts: verified")
    print("Reference word counts: verified")
    print("Validation-only sample IDs: verified")

    return df


# ============================================================
# 4. FEATURE-TO-LENGTH CORRELATIONS
# ============================================================

def analyze_feature_length_relationships(df):

    print("\nAnalyzing image feature relationships "
          "with reference lengths...")

    records = []

    length_columns = [
        "reference_chars",
        "reference_words",
    ]

    for feature in FEATURE_COLUMNS:

        for length_column in length_columns:

            result = spearmanr(
                df[feature],
                df[length_column]
            )

            records.append({
                "feature": feature,
                "reference_length": length_column,
                "samples": len(df),
                "spearman_rho": float(
                    result.statistic
                ),
                "p_value": float(
                    result.pvalue
                ),
            })

    return pd.DataFrame(records)


# ============================================================
# 5. RAW AND PARTIAL CORRELATION ANALYSIS
# ============================================================

def analyze_partial_correlations(df):

    print("\nCalculating raw and partial "
          "Spearman correlations...")

    records = []

    for outcome, control_column in OUTCOMES.items():

        print(
            f"\nOutcome: {outcome} | "
            f"Control: {control_column}"
        )

        for feature in FEATURE_COLUMNS:

            # Ordinary Spearman correlation.
            raw_result = spearmanr(
                df[feature],
                df[outcome]
            )

            # Partial Spearman correlation.
            partial_rho, partial_p = partial_spearman(
                df[feature],
                df[outcome],
                df[control_column]
            )

            records.append({
                "feature": feature,
                "outcome": outcome,
                "control_variable": control_column,
                "samples": len(df),

                "raw_spearman_rho": float(
                    raw_result.statistic
                ),

                "raw_spearman_p": float(
                    raw_result.pvalue
                ),

                "partial_spearman_rho": partial_rho,

                "partial_spearman_p": partial_p,
            })

    results = pd.DataFrame(records)

    # Apply FDR correction separately for CER and WER.
    results["partial_spearman_fdr_q"] = np.nan

    for outcome in OUTCOMES:

        mask = results["outcome"] == outcome

        results.loc[
            mask,
            "partial_spearman_fdr_q"
        ] = benjamini_hochberg(
            results.loc[
                mask,
                "partial_spearman_p"
            ].to_numpy()
        )

    return results


# ============================================================
# 6. SUMMARY GENERATION
# ============================================================

def generate_summary(
    df,
    length_results,
    partial_results
):

    width_char = length_results[
        (
            length_results["feature"] == "original_width"
        )
        &
        (
            length_results["reference_length"]
            == "reference_chars"
        )
    ].iloc[0]

    width_word = length_results[
        (
            length_results["feature"] == "original_width"
        )
        &
        (
            length_results["reference_length"]
            == "reference_words"
        )
    ].iloc[0]

    outcome_summaries = {}

    for outcome in OUTCOMES:

        subset = partial_results[
            partial_results["outcome"] == outcome
        ].copy()

        subset["absolute_partial_rho"] = (
            subset["partial_spearman_rho"].abs()
        )

        strongest = subset.sort_values(
            "absolute_partial_rho",
            ascending=False
        ).head(3)

        outcome_summaries[outcome] = {
            "control_variable": OUTCOMES[outcome],

            "strongest_partial_associations": [
                {
                    "feature": row["feature"],
                    "partial_rho": float(
                        row["partial_spearman_rho"]
                    ),
                    "raw_rho": float(
                        row["raw_spearman_rho"]
                    ),
                    "adjusted_q": float(
                        row["partial_spearman_fdr_q"]
                    ),
                }
                for _, row in strongest.iterrows()
            ],
        }

    return {
        "experiment": (
            "Experiment 22 - Reference-Length-Controlled "
            "Image Difficulty Analysis"
        ),

        "dataset": "IAM validation split",

        "samples": len(df),

        "method": (
            "Partial Spearman correlation using ranked "
            "variables and linear residualization."
        ),

        "significance_method": (
            "Conventional partial-correlation t approximation "
            "with n-3 degrees of freedom."
        ),

        "multiple_testing_correction": (
            "Benjamini-Hochberg FDR applied separately "
            "to seven image-feature tests for CER and WER."
        ),

        "cer_control_variable": "reference_chars",

        "wer_control_variable": "reference_words",

        "features_analyzed": FEATURE_COLUMNS,

        "excluded_features": {
            "original_height": (
                "Constant at 128 pixels across all samples."
            ),
            "aspect_ratio": (
                "Redundant with original_width because "
                "original_height is constant."
            ),
        },

        "width_reference_length_relationship": {
            "width_vs_reference_chars_rho": float(
                width_char["spearman_rho"]
            ),
            "width_vs_reference_chars_p": float(
                width_char["p_value"]
            ),
            "width_vs_reference_words_rho": float(
                width_word["spearman_rho"]
            ),
            "width_vs_reference_words_p": float(
                width_word["p_value"]
            ),
        },

        "outcome_summaries": outcome_summaries,

        "integrity": {
            "validation_only": True,
            "test_split_accessed": False,
            "model_loaded": False,
            "inference_performed": False,
            "training_performed": False,
            "image_preprocessing_performed": False,
        },

        "outputs": [
            "feature_length_correlations.csv",
            "partial_correlation_results.csv",
            "summary.json",
        ],
    }


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    print("\n========== SHIE EXPERIMENT 22 ==========")

    df = load_and_validate_data()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Analyze image characteristics against reference length.
    length_results = (
        analyze_feature_length_relationships(df)
    )

    # Analyze raw and controlled recognition correlations.
    partial_results = (
        analyze_partial_correlations(df)
    )

    # Generate experiment summary.
    summary = generate_summary(
        df,
        length_results,
        partial_results
    )

    # Save CSV outputs.
    length_results.to_csv(
        OUTPUT_DIR / "feature_length_correlations.csv",
        index=False
    )

    partial_results.to_csv(
        OUTPUT_DIR / "partial_correlation_results.csv",
        index=False
    )

    # Save JSON summary.
    with open(
        OUTPUT_DIR / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== EXPERIMENT 22 SUMMARY ==========")

    print(f"Samples analyzed: {len(df)}")

    print(
        "\nOriginal width vs reference characters:"
        f"\nSpearman rho: "
        f"{summary['width_reference_length_relationship']['width_vs_reference_chars_rho']:.6f}"
    )

    print(
        "\nOriginal width vs reference words:"
        f"\nSpearman rho: "
        f"{summary['width_reference_length_relationship']['width_vs_reference_words_rho']:.6f}"
    )

    print("\nPARTIAL CORRELATION RESULTS")

    display_columns = [
        "feature",
        "outcome",
        "raw_spearman_rho",
        "partial_spearman_rho",
        "partial_spearman_fdr_q",
    ]

    print(
        partial_results[display_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nExperiment 22 completed successfully.")


if __name__ == "__main__":
    main()
