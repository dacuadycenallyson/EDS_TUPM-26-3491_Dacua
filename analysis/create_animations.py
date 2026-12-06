
import pandas as pd
import plotly.express as px
from pathlib import Path


# ==========================================
# 1. SET PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs" / "animations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

dataset_file = DATA_DIR / "cams_cleaned_dataset.csv"
spatial_file = DATA_DIR / "inversion_spatial_temporal.csv"

df = pd.read_csv(dataset_file)
spatial_df = pd.read_csv(spatial_file)

df["timestamp"] = pd.to_datetime(df["timestamp"])
spatial_df["timestamp"] = pd.to_datetime(
    spatial_df["timestamp"]
)

required_columns = [
    "timestamp",
    "co_near_surface_kg_kg",
    "inversion_detected"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing column in cleaned dataset: {column}"
        )

required_spatial_columns = [
    "timestamp",
    "latitude",
    "longitude",
    "inversion_detected"
]

for column in required_spatial_columns:
    if column not in spatial_df.columns:
        raise ValueError(
            f"Missing column in spatial dataset: {column}"
        )


# ==========================================
# 3. ANIMATION 1:
# CO MIXING RATIO OVER TIME
# ==========================================

# Convert inversion classification to readable labels.
df["condition"] = df["inversion_detected"].map({
    True: "Inversion",
    False: "Non-inversion",
    1: "Inversion",
    0: "Non-inversion"
})

# Calculate mean CO for each condition and timestamp.
long_df = (
    df.groupby(
        ["timestamp", "condition"],
        as_index=False
    )
    .agg(
        co_mixing_ratio=(
            "co_near_surface_kg_kg",
            "mean"
        )
    )
)

# Convert CO values to ×10⁻⁹ kg/kg.
long_df["co_mixing_ratio"] = (
    long_df["co_mixing_ratio"] * 1e9
)

# Create daily animation frames.
long_df["date"] = (
    long_df["timestamp"].dt.strftime("%Y-%m-%d")
)

long_df["hour"] = (
    long_df["timestamp"].dt.hour
    + long_df["timestamp"].dt.minute / 60
)

long_df = long_df.sort_values(
    ["date", "condition", "hour"]
)

# Create animated line graph.
fig1 = px.line(
    long_df,
    x="hour",
    y="co_mixing_ratio",
    color="condition",
    animation_frame="date",
    animation_group="condition",
    markers=True,
    range_x=[0, 24],
    range_y=[
        0,
        long_df["co_mixing_ratio"].max() * 1.10
    ],
    category_orders={
        "condition": ["Inversion", "Non-inversion"]
    },
    title=(
        "CO Mixing Ratio Under Inversion "
        "and Non-Inversion Conditions"
    ),
    labels={
        "hour": "Time of Day (Hours)",
        "co_mixing_ratio": (
            "CO Mixing Ratio (×10⁻⁹ kg/kg)"
        ),
        "condition": "Condition",
        "date": "Date"
    }
)

fig1.update_layout(
    template="plotly_white",
    hovermode="x unified",
    legend_title_text="Condition",
    xaxis=dict(
        tickmode="linear",
        dtick=3
    )
)

animation1_path = (
    OUTPUT_DIR / "animation1_co_over_time.html"
)

fig1.write_html(
    animation1_path,
    include_plotlyjs=True
)

print("Animation 1 created successfully.")


# ==========================================
# 4. ANIMATION 2:
# SPATIAL DISTRIBUTION OF DETECTED INVERSIONS
# ==========================================

spatial_df["inversion_detected"] = (
    spatial_df["inversion_detected"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0
    })
)

spatial_df = spatial_df.dropna(
    subset=["inversion_detected"]
)

spatial_df["date"] = (
    spatial_df["timestamp"].dt.strftime("%Y-%m-%d")
)

# Count detected inversions for each location per day.
daily_df = (
    spatial_df
    .groupby(
        ["date", "latitude", "longitude"],
        as_index=False
    )
    .agg(
        inversion_count=("inversion_detected", "sum")
    )
)

fig2 = px.scatter(
    daily_df,
    x="longitude",
    y="latitude",
    animation_frame="date",
    size="inversion_count",
    color="inversion_count",
    hover_data=[
        "latitude",
        "longitude",
        "inversion_count"
    ],
    size_max=35,
    range_x=[
        daily_df["longitude"].min() - 0.5,
        daily_df["longitude"].max() + 0.5
    ],
    range_y=[
        daily_df["latitude"].min() - 0.5,
        daily_df["latitude"].max() + 0.5
    ],
    title=(
        "Daily Spatial Distribution "
        "of Detected Temperature Inversions"
    ),
    labels={
        "longitude": "Longitude",
        "latitude": "Latitude",
        "inversion_count": "Detected Inversions",
        "date": "Date"
    }
)

fig2.update_layout(
    template="plotly_white",
    xaxis_title="Longitude",
    yaxis_title="Latitude"
)

animation2_path = (
    OUTPUT_DIR / "animation2_inversion_distribution.html"
)

fig2.write_html(
    animation2_path,
    include_plotlyjs=True
)

print("Animation 2 created successfully.")
