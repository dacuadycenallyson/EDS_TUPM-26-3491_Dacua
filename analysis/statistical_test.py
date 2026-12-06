
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "co_comparison_by_timestamp.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "statistical_test_results.txt"
)

# Load data
df = pd.read_csv(INPUT_FILE)

differences = df["difference_percent"].dropna()

# Statistical tests
t_stat, t_pvalue = stats.ttest_1samp(
    differences, popmean=0
)

wilcoxon_stat, wilcoxon_pvalue = stats.wilcoxon(
    differences,
    alternative="two-sided"
)

# Descriptive statistics
count = len(differences)
mean_diff = differences.mean()
median_diff = differences.median()
std_diff = differences.std()

# 95% confidence interval for the mean
sem = stats.sem(differences)
ci = stats.t.interval(
    0.95,
    df=count - 1,
    loc=mean_diff,
    scale=sem
)

# Decision
alpha = 0.05

if wilcoxon_pvalue < alpha:
    decision = (
        "Statistically significant difference "
        "based on the Wilcoxon signed-rank test."
    )
else:
    decision = (
        "No statistically significant difference "
        "based on the Wilcoxon signed-rank test."
    )

# Display results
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
{decision}

================================
Note: The timestamps may not be
statistically independent because
weather conditions can persist over time.
Interpret results with this limitation.
"""

print(report)

OUTPUT_FILE.write_text(report, encoding="utf-8")

print("Saved:", OUTPUT_FILE)
