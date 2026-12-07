
from pathlib import Path

import numpy as np
import pandas as pd
import sys
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "cams_cleaned_dataset.csv"
PROCESSED = ROOT / "data" / "processed"
STATIC = ROOT / "outputs" / "static"
ANIMATIONS = ROOT / "outputs" / "animations"
TABLES = ROOT / "outputs" / "tables"

TIMESTAMP_COMPARISON = PROCESSED / "co_comparison_by_timestamp.csv"


def load_data():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    df = pd.read_csv(DATA)

    required = [
        "timestamp", "latitude", "longitude",
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "max_temperature_increase_k",
        "inversion_detected"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df


def clean_data(df):
    df = df.copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    numeric_columns = [
        "latitude", "longitude",
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "max_temperature_increase_k"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df["inversion_detected"] = (
        df["inversion_detected"]
        .astype(str).str.strip().str.lower()
        .map({
            "true": True, "1": True, "yes": True,
            "false": False, "0": False, "no": False
        })
    )

    df = df.dropna(subset=[
        "timestamp", "latitude", "longitude",
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "max_temperature_increase_k",
        "inversion_detected"
    ])

    df = df.drop_duplicates()

    if len(df) < 2:
        raise ValueError("Insufficient valid records for analysis.")

    return df


def descriptive_statistics(df):
    variables = [
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "max_temperature_increase_k"
    ]

    rows = []

    for column in variables:
        values = df[column].dropna().to_numpy(dtype=float)

        rows.append({
            "Variable": column,
            "Count": len(values),
            "Mean": np.mean(values),
            "Median": np.median(values),
            "Standard Deviation (sample)": np.std(values, ddof=1),
            "Variance (sample)": np.var(values, ddof=1),
            "Minimum": np.min(values),
            "Maximum": np.max(values),
            "Skewness": pd.Series(values).skew()
        })

    return pd.DataFrame(rows)


def compare_groups(df):
    result = df.groupby(
        "inversion_detected"
    )["co_near_surface_kg_kg"].agg(
        Count="count",
        Mean="mean",
        Median="median",
        Standard_Deviation="std",
        Variance="var"
    ).reset_index()

    result["inversion_detected"] = result[
        "inversion_detected"
    ].map({True: "Inversion", False: "Non-Inversion"})

    return result


def correlation_analysis(df):
    columns = [
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "max_temperature_increase_k"
    ]

    return df[columns].corr(method="pearson")


def outlier_analysis(df):
    rows = []

    for column in [
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "max_temperature_increase_k"
    ]:
        values = df[column].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = ((values < lower) | (values > upper)).sum()

        rows.append({
            "Variable": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower Bound": lower,
            "Upper Bound": upper,
            "Outlier Count": int(count)
        })

    return pd.DataFrame(rows)


def statistical_tests():
    if not TIMESTAMP_COMPARISON.exists():
        raise FileNotFoundError(
            "Timestamp comparison CSV is missing. "
            "Regenerate it using the timestamp comparison script first."
        )

    df = pd.read_csv(TIMESTAMP_COMPARISON)

    if "difference_percent" not in df.columns:
        raise ValueError("Missing difference_percent column.")

    differences = df["difference_percent"].dropna()

    if len(differences) < 2:
        raise ValueError("Insufficient timestamp comparisons.")

    if not np.isfinite(differences).all():
        raise ValueError("Non-finite percentage differences detected.")

    t_stat, t_pvalue = stats.ttest_1samp(
        differences, popmean=0
    )

    wilcoxon_stat, wilcoxon_pvalue = stats.wilcoxon(
        differences, alternative="two-sided"
    )

    count = len(differences)
    mean_diff = differences.mean()
    median_diff = differences.median()
    std_diff = differences.std()

    sem = stats.sem(differences)
    ci = stats.t.interval(
        0.95, df=count - 1, loc=mean_diff, scale=sem
    )

    decision = (
        "Statistically significant"
        if wilcoxon_pvalue < 0.05
        else "Not statistically significant"
    )

    report = f"""
STATISTICAL TEST RESULTS
================================
Number of timestamps: {count}

Mean percentage difference: {mean_diff:.2f}%
Median percentage difference: {median_diff:.2f}%
Standard deviation: {std_diff:.2f}%

95% Confidence Interval for Mean:
Lower: {ci[0]:.2f}%
Upper: {ci[1]:.2f}%

ONE-SAMPLE T-TEST
T-statistic: {t_stat:.4f}
P-value: {t_pvalue:.6g}

WILCOXON SIGNED-RANK TEST
Test statistic: {wilcoxon_stat:.4f}
P-value: {wilcoxon_pvalue:.6g}

DECISION (alpha = 0.05)
{decision} based on the Wilcoxon signed-rank test.

Note: Consecutive timestamps may not be independent.
Interpret results with this limitation.
================================
"""

    output_file = TABLES / "statistical_test_results.txt"
    output_file.write_text(report, encoding="utf-8")

    print("Statistical test results exported.")


def create_static_graphs(df):
    groups = [
        df.loc[df["inversion_detected"], "co_near_surface_kg_kg"],
        df.loc[~df["inversion_detected"], "co_near_surface_kg_kg"]
    ]

    plt.figure(figsize=(8, 5))
    plt.boxplot(
        groups,
        tick_labels=["Inversion", "Non-Inversion"]
    )
    plt.title("CO Concentration Comparison")
    plt.xlabel("Atmospheric Condition")
    plt.ylabel("Near-Surface CO (kg/kg)")
    plt.tight_layout()
    plt.savefig(STATIC / "graph1_co_comparison.png", dpi=300)
    plt.close()

    location = df.groupby(
        ["latitude", "longitude"]
    )["co_near_surface_kg_kg"].mean().reset_index()

    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        location["longitude"],
        location["latitude"],
        c=location["co_near_surface_kg_kg"],
        s=100
    )
    plt.colorbar(scatter, label="Mean CO (kg/kg)")
    plt.title("Average CO by Grid Location")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.tight_layout()
    plt.savefig(STATIC / "graph2_location_comparison.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(
        df["temperature_near_surface_k"],
        bins=25,
        edgecolor="black"
    )
    plt.title("Near-Surface Temperature Distribution")
    plt.xlabel("Temperature (K)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(STATIC / "graph3_temperature_distribution.png", dpi=300)
    plt.close()


def create_animations(df):
    daily = df.copy()
    daily["date"] = daily["timestamp"].dt.strftime("%Y-%m-%d")

    daily_co = daily.groupby(
        ["date", "inversion_detected"]
    )["co_near_surface_kg_kg"].mean().reset_index()

    daily_co["Condition"] = daily_co[
        "inversion_detected"
    ].map({True: "Inversion", False: "Non-Inversion"})

    fig1 = px.bar(
        daily_co,
        x="Condition",
        y="co_near_surface_kg_kg",
        color="Condition",
        animation_frame="date",
        range_y=[
            0, daily_co["co_near_surface_kg_kg"].max() * 1.15
        ],
        title="Daily CO Comparison During December 2024"
    )

    fig1.update_layout(
        xaxis_title="Atmospheric Condition",
        yaxis_title="Mean Near-Surface CO (kg/kg)"
    )

    fig1.write_html(
        ANIMATIONS / "animation1_co_over_time.html",
        include_plotlyjs=True
    )

    location_daily = daily.groupby(
        ["date", "latitude", "longitude"]
    )["inversion_detected"].mean().reset_index()

    location_daily["Inversion Indicator"] = (
        location_daily["inversion_detected"] * 100
    )

    fig2 = px.scatter(
        location_daily,
        x="longitude",
        y="latitude",
        animation_frame="date",
        size="Inversion Indicator",
        color="Inversion Indicator",
        range_x=[
            location_daily["longitude"].min() - 0.2,
            location_daily["longitude"].max() + 0.2
        ],
        range_y=[
            location_daily["latitude"].min() - 0.2,
            location_daily["latitude"].max() + 0.2
        ],
        range_color=[0, 100],
        title="Daily Inversion Indicator by Grid Location",
        labels={
            "longitude": "Longitude",
            "latitude": "Latitude",
            "Inversion Indicator": "Inversion Indicator (%)"
        }
    )

    fig2.write_html(
        ANIMATIONS / "animation2_inversion_distribution.html",
        include_plotlyjs=True
    )


def save_results(df):
    statistics = descriptive_statistics(df)
    comparison = compare_groups(df)
    correlation = correlation_analysis(df)
    outliers = outlier_analysis(df)

    for folder in [PROCESSED, TABLES]:
        statistics.to_csv(folder / "statistical_summary.csv", index=False)
        comparison.to_csv(folder / "group_comparison.csv", index=False)
        correlation.to_csv(folder / "correlation_results.csv")
        outliers.to_csv(folder / "outlier_summary.csv", index=False)

def run_pipeline():
    print("ENV-01: Starting analysis pipeline...")

    try:
        df = load_data()
        df = clean_data(df)

        save_results(df)

        # Generate timestamp-level CO comparison first
        comparison_script = Path(__file__).resolve().parent / "check_co_by_timestamp.py"

        import subprocess
        subprocess.run(
            [sys.executable, str(comparison_script)],
            check=True
        )

        # Run statistical tests after comparison CSV is generated
        statistical_tests()

        create_static_graphs(df)
        create_animations(df)

        print("ENV-01: Analysis pipeline completed successfully.")

    except Exception as e:
        print(f"PIPELINE ERROR: {e}")
        raise


if __name__ == "__main__":
    run_pipeline()