
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. SET PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs" / "graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

df = pd.read_csv(
    DATA_DIR / "cams_cleaned_dataset.csv"
)

location_df = pd.read_csv(
    DATA_DIR / "co_comparison_by_location.csv"
)

strength_df = pd.read_csv(
    DATA_DIR / "inversion_strength_diagnostic.csv"
)

df["timestamp"] = pd.to_datetime(df["timestamp"])


# ==========================================
# 3. GRAPH 1:
# MEAN CO BY INVERSION CONDITION
# ==========================================

group_means = (
    df.groupby("inversion_detected")[
        "co_near_surface_kg_kg"
    ].mean()
)

labels = []
means = []

for condition, label in [
    (True, "Inversion"),
    (False, "Non-inversion")
]:
    if condition in group_means.index:
        labels.append(label)
        means.append(group_means.loc[condition] * 1e9)

plt.figure(figsize=(8, 6))

plt.bar(labels, means)

plt.ylabel("Mean CO Mixing Ratio (×10⁻⁹ kg/kg)")
plt.title("Mean CO Mixing Ratio by Inversion Condition")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "graph1_co_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 4. GRAPH 2:
# MEAN CO BY GEOGRAPHIC LOCATION
# ==========================================

plt.figure(figsize=(10, 6))

location_df["location"] = (
    location_df["latitude"].round(2).astype(str)
    + ", "
    + location_df["longitude"].round(2).astype(str)
)

plt.bar(
    location_df["location"],
    location_df["mean_co_kg_kg"] * 1e9
)

plt.xlabel("Grid Location (Latitude, Longitude)")
plt.ylabel("Mean CO Mixing Ratio (×10⁻⁹ kg/kg)")
plt.title("Mean Near-Surface CO Mixing Ratio by Location")

plt.xticks(
    rotation=45,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "graph2_location_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 5. GRAPH 3:
# DISTRIBUTION OF TEMPERATURE INCREASES
# ==========================================

plt.figure(figsize=(8, 6))

temperature_increases = (
    strength_df["max_temperature_increase_k"]
    .dropna()
)

plt.hist(
    temperature_increases,
    bins=20,
    edgecolor="black"
)

plt.axvline(
    0.1,
    linestyle="--",
    label="Inversion threshold (0.1 K)"
)

plt.xlabel("Maximum Adjacent-Level Temperature Increase (K)")
plt.ylabel("Frequency")
plt.title("Distribution of Maximum Vertical Temperature Increases")

plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "graph3_temperature_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 6. CONFIRM GENERATED FILES
# ==========================================

print("\nALL THREE GRAPHS GENERATED SUCCESSFULLY")

for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(file.name)
