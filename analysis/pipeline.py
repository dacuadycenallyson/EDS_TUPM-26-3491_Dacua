
import xarray as xr
import pandas as pd
import numpy as np
from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

INVERSION_THRESHOLD_K = 0.1

START_DATE = "2024-12-01"
END_DATE = "2024-12-31"

MIN_LATITUDE = 14.25
MAX_LATITUDE = 16.50
MIN_LONGITUDE = 120.00
MAX_LONGITUDE = 122.25


# =========================================================
# 1. LOAD DATA
# =========================================================

def load_data():
    """Load CAMS model-level and surface datasets."""

    model_ds = xr.open_dataset(RAW_DIR / "data_mlev.nc")
    surface_ds = xr.open_dataset(RAW_DIR / "data_sfc.nc")

    return model_ds, surface_ds


# =========================================================
# 2. CALCULATE HYBRID MODEL-LEVEL PRESSURE
# =========================================================

def calculate_hybrid_pressure(model_ds, surface_ds):
    """Calculate full-level pressure using hybrid coefficients."""

    pv = np.asarray(
        model_ds["t"].attrs["GRIB_pv"],
        dtype=float
    )

    a = pv[:61]
    b = pv[61:]

    sp = surface_ds["sp"]

    a_da = xr.DataArray(a, dims=["half_level"])
    b_da = xr.DataArray(b, dims=["half_level"])

    p_half = a_da + b_da * sp

    upper = p_half.isel(
        half_level=slice(0, 60)
    )

    lower = p_half.isel(
        half_level=slice(1, 61)
    )

    upper = upper.assign_coords(
        half_level=np.arange(1, 61)
    )

    lower = lower.assign_coords(
        half_level=np.arange(1, 61)
    )

    p_full = (upper + lower) / 2

    p_full = p_full.rename(
        {"half_level": "model_level"}
    )

    p_full = p_full.transpose(
        "valid_time",
        "model_level",
        "latitude",
        "longitude"
    )

    # Select the model levels available in the dataset.
    model_levels = model_ds.model_level.values

    p_full = p_full.sel(
        model_level=model_levels
    )

    # Convert Pa to hPa.
    p_full = p_full / 100

    # Arrange from near-surface to higher levels.
    temperature = model_ds["t"].isel(
        model_level=slice(None, None, -1)
    ).values

    carbon_monoxide = model_ds["co"].isel(
        model_level=slice(None, None, -1)
    ).values

    pressure = p_full.isel(
        model_level=slice(None, None, -1)
    ).values

    reversed_levels = model_levels[::-1]

    surface_pressure = (
        surface_ds["sp"] / 100
    ).values

    return (
        temperature,
        carbon_monoxide,
        pressure,
        surface_pressure,
        reversed_levels
    )


# =========================================================
# 3. DETECT TEMPERATURE INVERSIONS
# =========================================================

def detect_inversions(
    temperature,
    carbon_monoxide,
    pressure,
    surface_pressure
):
    """Detect temperature increases between valid adjacent levels."""

    # A level is valid when it is above ground and has
    # finite temperature and pressure values.
    valid = (
        (pressure <= surface_pressure[:, None, :, :])
        & np.isfinite(temperature)
        & np.isfinite(pressure)
    )

    # Compare the upper level with the lower level.
    differences = (
        temperature[:, 1:, :, :]
        - temperature[:, :-1, :, :]
    )

    valid_pairs = (
        valid[:, 1:, :, :]
        & valid[:, :-1, :, :]
    )

    # A profile needs at least two valid levels.
    valid_profiles = (
        np.sum(valid, axis=1) >= 2
    )

    # Maximum valid temperature increase in each profile.
    masked_differences = np.where(
        valid_pairs,
        differences,
        np.nan
    )

    with np.errstate(
        invalid="ignore",
        all="ignore"
    ):
        max_increase = np.nanmax(
            masked_differences,
            axis=1
        )

    max_increase = np.where(
        valid_profiles,
        max_increase,
        np.nan
    )

    # Detect an inversion if any valid adjacent pair
    # has a temperature increase greater than 0.1 K.
    detected = np.any(
        valid_pairs
        & (differences > INVERSION_THRESHOLD_K),
        axis=1
    )

    detected = detected & valid_profiles

    # Count valid temperature-pressure levels.
    valid_level_count = np.sum(
        valid,
        axis=1
    )

    # Find the first valid level, starting near the surface.
    nearest_index = np.argmax(
        valid,
        axis=1
    )

    has_valid_level = np.any(
        valid,
        axis=1
    )

    time_index, lat_index, lon_index = np.indices(
        nearest_index.shape
    )

    nearest_temperature = temperature[
        time_index,
        nearest_index,
        lat_index,
        lon_index
    ]

    nearest_pressure = pressure[
        time_index,
        nearest_index,
        lat_index,
        lon_index
    ]

    # Select CO independently, using the nearest valid
    # above-ground level with a finite CO value.
    valid_co = (
        (pressure <= surface_pressure[:, None, :, :])
        & np.isfinite(pressure)
        & np.isfinite(carbon_monoxide)
    )

    nearest_co_index = np.argmax(
        valid_co,
        axis=1
    )

    has_valid_co = np.any(
        valid_co,
        axis=1
    )

    nearest_co = carbon_monoxide[
        time_index,
        nearest_co_index,
        lat_index,
        lon_index
    ]

    nearest_co = np.where(
        has_valid_co,
        nearest_co,
        np.nan
    )

    nearest_temperature = np.where(
        has_valid_level,
        nearest_temperature,
        np.nan
    )

    nearest_pressure = np.where(
        has_valid_level,
        nearest_pressure,
        np.nan
    )

    return {
        "inversion_detected": detected,
        "max_temperature_increase_k": max_increase,
        "valid_levels": valid_level_count,
        "co_near_surface_kg_kg": nearest_co,
        "temperature_near_surface_k": nearest_temperature,
        "near_surface_pressure_hpa": nearest_pressure
    }


# =========================================================
# 4. BUILD DATASET
# =========================================================

def build_dataset(model_ds, surface_ds):
    """Build a row-based dataset from the CAMS files."""

    (
        temperature,
        carbon_monoxide,
        pressure,
        surface_pressure,
        model_levels
    ) = calculate_hybrid_pressure(
        model_ds,
        surface_ds
    )

    results = detect_inversions(
        temperature,
        carbon_monoxide,
        pressure,
        surface_pressure
    )

    timestamps = pd.to_datetime(
        model_ds.valid_time.values
    )

    latitudes = model_ds.latitude.values
    longitudes = model_ds.longitude.values

    rows = []

    for ti, timestamp in enumerate(timestamps):
        for yi, latitude in enumerate(latitudes):
            for xi, longitude in enumerate(longitudes):

                rows.append({
                    "timestamp": timestamp,
                    "latitude": float(latitude),
                    "longitude": float(longitude),

                    "surface_pressure_hpa": float(
                        surface_pressure[ti, yi, xi]
                    ),

                    "co_near_surface_kg_kg": float(
                        results["co_near_surface_kg_kg"][ti, yi, xi]
                    ),

                    "temperature_near_surface_k": float(
                        results["temperature_near_surface_k"][ti, yi, xi]
                    ),

                    "near_surface_pressure_hpa": float(
                        results["near_surface_pressure_hpa"][ti, yi, xi]
                    ),

                    "max_temperature_increase_k": float(
                        results["max_temperature_increase_k"][ti, yi, xi]
                    ),

                    "inversion_detected": bool(
                        results["inversion_detected"][ti, yi, xi]
                    ),

                    "valid_levels": int(
                        results["valid_levels"][ti, yi, xi]
                    )
                })

    return pd.DataFrame(rows)


# =========================================================
# 5. FILTER DATASET
# =========================================================

def filter_dataset(df):
    """Apply the selected date and geographic filters."""

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    filtered = df[
        (df["timestamp"] >= START_DATE)
        & (df["timestamp"] < "2025-01-01")
        & (df["latitude"] >= MIN_LATITUDE)
        & (df["latitude"] <= MAX_LATITUDE)
        & (df["longitude"] >= MIN_LONGITUDE)
        & (df["longitude"] <= MAX_LONGITUDE)
    ].copy()

    return filtered


# =========================================================
# 6. CLEAN DATASET
# =========================================================

def clean_dataset(df):
    """Remove invalid records and standardize data types."""

    numeric_columns = [
        "surface_pressure_hpa",
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "near_surface_pressure_hpa",
        "max_temperature_increase_k",
        "valid_levels"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=[
            "timestamp",
            "latitude",
            "longitude",
            "surface_pressure_hpa",
            "co_near_surface_kg_kg",
            "temperature_near_surface_k",
            "near_surface_pressure_hpa"
        ]
    )

    df["inversion_detected"] = (
        df["inversion_detected"].astype(bool)
    )

    df = df.drop_duplicates()

    return df.reset_index(drop=True)


# =========================================================
# 7. CALCULATE DESCRIPTIVE STATISTICS
# =========================================================

def calculate_statistics(df):
    """Calculate descriptive statistics for numerical variables."""

    columns = [
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "surface_pressure_hpa"
    ]

    summary = []

    for column in columns:
        values = df[column].dropna()

        summary.append({
            "variable": column,
            "count": values.count(),
            "mean": values.mean(),
            "median": values.median(),
            "standard_deviation": values.std(),
            "variance": values.var(),
            "minimum": values.min(),
            "maximum": values.max(),
            "range": values.max() - values.min(),
            "q1": values.quantile(0.25),
            "q3": values.quantile(0.75),
            "iqr": (
                values.quantile(0.75)
                - values.quantile(0.25)
            ),
            "skewness": values.skew()
        })

    return pd.DataFrame(summary)


# =========================================================
# 8. COMPARE INVERSION GROUPS
# =========================================================

def compare_groups(df):
    """Compare CO and temperature between inversion groups."""

    comparison = (
        df.groupby("inversion_detected")
        .agg(
            profile_count=("inversion_detected", "size"),
            mean_co_kg_kg=("co_near_surface_kg_kg", "mean"),
            median_co_kg_kg=("co_near_surface_kg_kg", "median"),
            mean_temperature_k=("temperature_near_surface_k", "mean"),
            mean_surface_pressure_hpa=("surface_pressure_hpa", "mean"),
            mean_temperature_increase_k=(
                "max_temperature_increase_k",
                "mean"
            )
        )
        .reset_index()
    )

    return comparison


# =========================================================
# 9. CORRELATION ANALYSIS
# =========================================================

def calculate_correlation(df):
    """Calculate Pearson correlations between numerical variables."""

    columns = [
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "surface_pressure_hpa",
        "max_temperature_increase_k"
    ]

    return df[columns].corr(method="pearson")


# =========================================================
# 10. OUTLIER ASSESSMENT
# =========================================================

def calculate_outliers(df):
    """Identify potential outliers using the IQR method."""

    columns = [
        "co_near_surface_kg_kg",
        "temperature_near_surface_k",
        "surface_pressure_hpa"
    ]

    results = []

    for column in columns:
        values = df[column].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = values[
            (values < lower_bound)
            | (values > upper_bound)
        ]

        results.append({
            "variable": column,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": len(outliers),
            "outlier_percentage": (
                len(outliers) / len(values) * 100
                if len(values) > 0 else np.nan
            )
        })

    return pd.DataFrame(results)


# =========================================================
# 11. PREPARE VISUALIZATION DATA
# =========================================================

def prepare_visualization_data(df):
    """Create CSV files required by the graph and animation scripts."""

    # CO comparison over time.
    by_timestamp = (
        df.groupby("timestamp")
        .agg(
            mean_co_kg_kg=("co_near_surface_kg_kg", "mean"),
            mean_temperature_k=("temperature_near_surface_k", "mean"),
            inversion_count=("inversion_detected", "sum"),
            profile_count=("inversion_detected", "size")
        )
        .reset_index()
    )

    by_timestamp.to_csv(
        PROCESSED_DIR / "co_comparison_by_timestamp.csv",
        index=False
    )

    # CO comparison by location.
    by_location = (
        df.groupby(["latitude", "longitude"])
        .agg(
            mean_co_kg_kg=("co_near_surface_kg_kg", "mean"),
            mean_temperature_k=("temperature_near_surface_k", "mean"),
            inversion_count=("inversion_detected", "sum"),
            profile_count=("inversion_detected", "size")
        )
        .reset_index()
    )

    by_location.to_csv(
        PROCESSED_DIR / "co_comparison_by_location.csv",
        index=False
    )

    # Spatial and temporal inversion data.
    spatial_temporal = (
        df.groupby([
            "timestamp",
            "latitude",
            "longitude"
        ])
        .agg(
            inversion_detected=("inversion_detected", "max"),
            co_near_surface_kg_kg=("co_near_surface_kg_kg", "mean"),
            max_temperature_increase_k=(
                "max_temperature_increase_k",
                "max"
            )
        )
        .reset_index()
    )

    spatial_temporal.to_csv(
        PROCESSED_DIR / "inversion_spatial_temporal.csv",
        index=False
    )

    # Inversion strength diagnostic.
    inversion_strength = df[
        df["inversion_detected"]
    ][[
        "timestamp",
        "latitude",
        "longitude",
        "max_temperature_increase_k",
        "co_near_surface_kg_kg"
    ]].copy()

    inversion_strength.to_csv(
        PROCESSED_DIR / "inversion_strength_diagnostic.csv",
        index=False
    )


# =========================================================
# 12. SAVE ANALYSIS OUTPUTS
# =========================================================

def save_outputs(
    df,
    statistics,
    comparison,
    correlation,
    outliers
):
    """Save the cleaned dataset and statistical results."""

    df.to_csv(
        PROCESSED_DIR / "cams_cleaned_dataset.csv",
        index=False
    )

    statistics.to_csv(
        PROCESSED_DIR / "statistical_summary.csv",
        index=False
    )

    comparison.to_csv(
        PROCESSED_DIR / "group_comparison.csv",
        index=False
    )

    correlation.to_csv(
        PROCESSED_DIR / "correlation_results.csv"
    )

    outliers.to_csv(
        PROCESSED_DIR / "outlier_summary.csv",
        index=False
    )


# =========================================================
# 13. MAIN PIPELINE
# =========================================================

def main():

    print("\nCAMS ENGINEERING DATA ANALYTICS")
    print("=" * 55)

    model_ds, surface_ds = load_data()

    try:
        print("\n1. BUILDING DATASET")

        df = build_dataset(
            model_ds,
            surface_ds
        )

        print("Initial rows:", len(df))

        print("\n2. FILTERING DATASET")

        df = filter_dataset(df)

        print("Rows after filtering:", len(df))

        print("\n3. CLEANING DATASET")

        df = clean_dataset(df)

        print("Rows after cleaning:", len(df))

        print("\n4. INVERSION VALIDATION")

        inversion_counts = (
            df["inversion_detected"]
            .value_counts()
            .sort_index()
        )

        print("Non-inversion profiles:", int(
            inversion_counts.get(False, 0)
        ))

        print("Inversion profiles:", int(
            inversion_counts.get(True, 0)
        ))

        print(
            "Threshold:",
            f"> {INVERSION_THRESHOLD_K} K"
        )

        print("\n5. DESCRIPTIVE STATISTICS")

        statistics = calculate_statistics(df)

        print(
            statistics.to_string(index=False)
        )

        print("\n6. GROUP COMPARISON")

        comparison = compare_groups(df)

        print(
            comparison.to_string(index=False)
        )

        print("\n7. CORRELATION ANALYSIS")

        correlation = calculate_correlation(df)

        print(
            correlation.to_string()
        )

        print("\n8. OUTLIER ASSESSMENT")

        outliers = calculate_outliers(df)

        print(
            outliers.to_string(index=False)
        )

        print("\n9. PREPARING VISUALIZATION DATA")

        prepare_visualization_data(df)

        print("\n10. SAVING OUTPUTS")

        save_outputs(
            df,
            statistics,
            comparison,
            correlation,
            outliers
        )

        print("\nPIPELINE COMPLETED")
        print("=" * 55)

        print(
            "Cleaned dataset:",
            PROCESSED_DIR / "cams_cleaned_dataset.csv"
        )

    finally:
        model_ds.close()
        surface_ds.close()


if __name__ == "__main__":
    main()
