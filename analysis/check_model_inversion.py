
import xarray as xr
import pandas as pd
import numpy as np
from pathlib import Path


# =====================================================
# 1. PROJECT DIRECTORIES AND SETTINGS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

INVERSION_THRESHOLD_K = 0.1

# Selected dataset subset: December 2024, study-area grid
START_DATE = "2024-12-01"
END_DATE = "2024-12-31"

MIN_LATITUDE = 14.25
MAX_LATITUDE = 16.50

MIN_LONGITUDE = 120.00
MAX_LONGITUDE = 122.25


# =====================================================
# 2. LOAD DATA
# =====================================================

def load_data():
    """Load CAMS model-level and surface NetCDF files."""

    model_path = RAW_DIR / "data_mlev.nc"
    surface_path = RAW_DIR / "data_sfc.nc"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing file: {model_path}")

    if not surface_path.exists():
        raise FileNotFoundError(f"Missing file: {surface_path}")

    ds_model = xr.open_dataset(model_path)
    ds_surface = xr.open_dataset(surface_path)

    required_model = ["t", "co"]
    required_surface = ["sp"]

    for variable in required_model:
        if variable not in ds_model:
            ds_model.close()
            ds_surface.close()
            raise ValueError(f"Missing model variable: {variable}")

    for variable in required_surface:
        if variable not in ds_surface:
            ds_model.close()
            ds_surface.close()
            raise ValueError(f"Missing surface variable: {variable}")

    return ds_model, ds_surface


# =====================================================
# 3. CALCULATE HYBRID MODEL-LEVEL PRESSURE
# =====================================================

def calculate_hybrid_pressure(ds_model, ds_surface):
    """Calculate full-level pressure using hybrid coefficients."""

    pv = np.asarray(
        ds_model["t"].attrs["GRIB_pv"],
        dtype=float
    )

    if len(pv) != 122:
        raise ValueError(
            "Unexpected GRIB_pv coefficient count. "
            "Expected 122 values."
        )

    a = pv[:61]
    b = pv[61:]

    surface_pressure = ds_surface["sp"].values

    # Half-level pressure:
    # p_half = A + B * surface_pressure

    p_half = (
        a[None, :, None, None]
        + b[None, :, None, None]
        * surface_pressure[:, None, :, :]
    )

    # Full-level pressure is the average
    # of two neighboring half-level pressures.

    p_full = (
        (p_half[:, :-1, :, :] + p_half[:, 1:, :, :])
        / 2
    ) / 100

    # Convert pressure from Pa to hPa

    model_levels = ds_model["model_level"].values.astype(int)

    # Select the model levels available in the dataset.
    # Hybrid coefficients contain 60 full levels.

    indices = model_levels - 1

    if np.any(indices < 0) or np.any(indices >= 60):
        raise ValueError("Invalid model-level coordinates.")

    p_full = p_full[:, indices, :, :]

    # Reverse levels so that the nearest-surface
    # model level comes first.

    p_full = p_full[:, ::-1, :, :]

    return p_full


# =====================================================
# 4. DETECT TEMPERATURE INVERSIONS
# =====================================================

def detect_inversions(ds_model, ds_surface, pressure):
    """Detect inversion profiles using adjacent model levels."""

    temperature = ds_model["t"].values[:, ::-1, :, :]

    carbon_monoxide = ds_model["co"].values[:, ::-1, :, :]

    surface_pressure = (
        ds_surface["sp"].values / 100
    )

    model_levels = (
        ds_model["model_level"].values[::-1]
    )

    # Valid levels must be above the surface,
    # have finite pressure, and have finite temperature and CO.

    valid = (
        (pressure <= surface_pressure[:, None, :, :])
        & np.isfinite(pressure)
        & np.isfinite(temperature)
        & np.isfinite(carbon_monoxide)
    )

    # A valid profile must contain at least two levels.

    valid_profiles = np.sum(valid, axis=1) >= 2

    # Temperature difference:
    # upper-level temperature minus lower-level temperature.

    differences = (
        temperature[:, 1:, :, :]
        - temperature[:, :-1, :, :]
    )

    valid_pairs = (
        valid[:, 1:, :, :]
        & valid[:, :-1, :, :]
    )

    # Determine whether any adjacent valid pair
    # exceeds the selected inversion threshold.

    inversion_detected = np.any(
        valid_pairs
        & (differences > INVERSION_THRESHOLD_K),
        axis=1
    )

    # Calculate maximum valid adjacent-level temperature increase.

    masked_differences = np.where(
        valid_pairs,
        differences,
        -np.inf
    )

    max_increase = np.max(
        masked_differences,
        axis=1
    )

    has_valid_pair = np.any(valid_pairs, axis=1)

    max_increase = np.where(
        has_valid_pair,
        max_increase,
        np.nan
    )

    # Select the first valid level from the surface upward.

    nearest_index = np.argmax(valid, axis=1)

    near_surface_temperature = np.take_along_axis(
        temperature,
        nearest_index[:, None, :, :],
        axis=1
    )[:, 0, :, :]

    near_surface_co = np.take_along_axis(
        carbon_monoxide,
        nearest_index[:, None, :, :],
        axis=1
    )[:, 0, :, :]

    near_surface_pressure = np.take_along_axis(
        pressure,
        nearest_index[:, None, :, :],
        axis=1
    )[:, 0, :, :]

    near_surface_model_level = model_levels[nearest_index]

    return {
        "valid_profiles": valid_profiles,
        "inversion_detected": inversion_detected,
        "max_temperature_increase_k": max_increase,
        "near_surface_temperature_k": near_surface_temperature,
        "near_surface_co_kg_kg": near_surface_co,
        "near_surface_pressure_hpa": near_surface_pressure,
        "near_surface_model_level": near_surface_model_level
    }


# =====================================================
# 5. BUILD PROFILE DATASET
# =====================================================

def build_dataset(ds_model, ds_surface, pressure, results):
    """Build one record for each valid time and grid location."""

    valid_profiles = results["valid_profiles"]

    times = pd.to_datetime(
        ds_model["valid_time"].values
    )

    latitudes = ds_model["latitude"].values
    longitudes = ds_model["longitude"].values

    time_grid, lat_grid, lon_grid = np.meshgrid(
        times,
        latitudes,
        longitudes,
        indexing="ij"
    )

    surface_pressure = (
        ds_surface["sp"].values / 100
    )

    data = {
        "timestamp": time_grid.flatten(),
        "latitude": lat_grid.flatten(),
        "longitude": lon_grid.flatten(),
        "surface_pressure_hpa": surface_pressure.flatten(),
        "near_surface_pressure_hpa":
            results["near_surface_pressure_hpa"].flatten(),
        "near_surface_model_level":
            results["near_surface_model_level"].flatten(),
        "near_surface_co_kg_kg":
            results["near_surface_co_kg_kg"].flatten(),
        "near_surface_temperature_k":
            results["near_surface_temperature_k"].flatten(),
        "max_temperature_increase_k":
            results["max_temperature_increase_k"].flatten(),
        "inversion_detected":
            results["inversion_detected"].flatten(),
        "valid_level_count":
            np.sum(
                np.isfinite(pressure),
                axis=1
            ).flatten()
    }

    df = pd.DataFrame(data)

    # Keep only profiles with at least two valid levels.

    df = df.loc[valid_profiles.flatten()].copy()

    return df


# =====================================================
# 6. FILTER THE SELECTED DATASET SUBSET
# =====================================================

def filter_dataset(df):
    """Apply the selected date and geographical filters."""

    before = len(df)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df[
        (df["timestamp"] >= pd.Timestamp(START_DATE))
        & (
            df["timestamp"]
            < pd.Timestamp(END_DATE) + pd.Timedelta(days=1)
        )
        & df["latitude"].between(
            MIN_LATITUDE,
            MAX_LATITUDE
        )
        & df["longitude"].between(
            MIN_LONGITUDE,
            MAX_LONGITUDE
        )
    ].copy()

    print("\nFILTER SUMMARY")
    print("Rows before filter:", before)
    print("Rows after filter:", len(df))
    print("Date range:", START_DATE, "to", END_DATE)
    print(
        "Latitude range:",
        MIN_LATITUDE,
        "to",
        MAX_LATITUDE
    )
    print(
        "Longitude range:",
        MIN_LONGITUDE,
        "to",
        MAX_LONGITUDE
    )

    if df.empty:
        raise ValueError(
            "No observations remain after applying the selected filters."
        )

    return df


# =====================================================
# 7. CLEAN DATASET
# =====================================================

def clean_dataset(df):
    """Convert data types, remove duplicates, and handle missing values."""

    initial_rows = len(df)

    numeric_columns = [
        "latitude",
        "longitude",
        "surface_pressure_hpa",
        "near_surface_pressure_hpa",
        "near_surface_model_level",
        "near_surface_co_kg_kg",
        "near_surface_temperature_k",
        "max_temperature_increase_k",
        "valid_level_count"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["inversion_detected"] = (
        df["inversion_detected"].astype(bool)
    )

    missing_before = df.isna().sum()

    duplicate_count = df.duplicated(
        subset=["timestamp", "latitude", "longitude"]
    ).sum()

    df = df.drop_duplicates(
        subset=["timestamp", "latitude", "longitude"]
    )

    required_columns = [
        "timestamp",
        "latitude",
        "longitude",
        "surface_pressure_hpa",
        "near_surface_co_kg_kg",
        "near_surface_temperature_k",
        "max_temperature_increase_k"
    ]

    df = df.dropna(
        subset=required_columns
    ).copy()

    # Flag invalid physical values rather than silently retaining them.

    invalid = (
        (df["surface_pressure_hpa"] <= 0)
        | (df["near_surface_pressure_hpa"] <= 0)
        | (df["near_surface_co_kg_kg"] < 0)
        | (df["valid_level_count"] < 2)
    )

    invalid_count = int(invalid.sum())

    df = df.loc[~invalid].copy()

    print("\nCLEANING SUMMARY")
    print("Initial rows:", initial_rows)
    print("Duplicate rows found:", duplicate_count)
    print("Missing values before cleaning:")
    print(missing_before)
    print("Invalid rows excluded:", invalid_count)
    print("Final rows:", len(df))

    if df.empty:
        raise ValueError(
            "No valid observations remain after cleaning."
        )

    return df


# =====================================================
# 8. DESCRIPTIVE STATISTICS AND OUTLIER ASSESSMENT
# =====================================================

def calculate_statistics(df):
    """Calculate NumPy statistics and IQR outlier summaries."""

    variables = [
        "near_surface_co_kg_kg",
        "near_surface_temperature_k",
        "surface_pressure_hpa"
    ]

    summary_rows = []
    outlier_rows = []

    for column in variables:

        values = df[column].dropna().to_numpy(dtype=float)

        if len(values) == 0:
            continue

        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (
            (values < lower_bound)
            | (values > upper_bound)
        )

        summary_rows.append({
            "variable": column,
            "count": len(values),
            "mean": np.mean(values),
            "median": np.median(values),
            "sample_std": (
                np.std(values, ddof=1)
                if len(values) >= 2 else np.nan
            ),
            "sample_variance": (
                np.var(values, ddof=1)
                if len(values) >= 2 else np.nan
            ),
            "minimum": np.min(values),
            "maximum": np.max(values),
            "range": np.ptp(values),
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "skewness": pd.Series(values).skew()
        })

        outlier_rows.append({
            "variable": column,
            "method": "IQR rule (1.5 × IQR)",
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": int(np.sum(outlier_mask)),
            "outlier_percentage": (
                np.mean(outlier_mask) * 100
            )
        })

    statistics_df = pd.DataFrame(summary_rows)
    outliers_df = pd.DataFrame(outlier_rows)

    return statistics_df, outliers_df


# =====================================================
# 9. GROUP COMPARISON
# =====================================================

def compare_groups(df):
    """Compare inversion and non-inversion profiles."""

    working = df.copy()

    working["condition"] = np.where(
        working["inversion_detected"],
        "Inversion",
        "Non-inversion"
    )

    variables = [
        "near_surface_co_kg_kg",
        "near_surface_temperature_k"
    ]

    rows = []

    for condition, group in working.groupby("condition"):

        for column in variables:

            values = group[column].dropna().to_numpy()

            rows.append({
                "condition": condition,
                "variable": column,
                "count": len(values),
                "mean": np.mean(values),
                "median": np.median(values),
                "sample_std": (
                    np.std(values, ddof=1)
                    if len(values) >= 2 else np.nan
                ),
                "sample_variance": (
                    np.var(values, ddof=1)
                    if len(values) >= 2 else np.nan
                )
            })

    return pd.DataFrame(rows)


# =====================================================
# 10. CORRELATION ANALYSIS
# =====================================================

def calculate_correlation(df):
    """Calculate Pearson correlations between numerical variables."""

    variables = [
        "near_surface_co_kg_kg",
        "near_surface_temperature_k",
        "surface_pressure_hpa"
    ]

    rows = []

    for first in variables:
        for second in variables:

            pair = df[[first, second]].dropna()

            if (
                len(pair) < 2
                or pair[first].nunique() < 2
                or pair[second].nunique() < 2
            ):
                correlation = np.nan
            else:
                correlation = np.corrcoef(
                    pair[first].to_numpy(),
                    pair[second].to_numpy()
                )[0, 1]

            rows.append({
                "variable_1": first,
                "variable_2": second,
                "pearson_correlation": correlation,
                "pair_count": len(pair)
            })

    return pd.DataFrame(rows)


# =====================================================
# 11. PREPARE VISUALIZATION DATA
# =====================================================

def prepare_visualization_data(df):
    """Create consistent data files for graphs and animations."""

    working = df.copy()

    working["co_scaled"] = (
        working["near_surface_co_kg_kg"] * 1e9
    )

    working["condition"] = np.where(
        working["inversion_detected"],
        "Inversion",
        "Non-inversion"
    )

    # CO comparison by timestamp

    timestamp_df = (
        working
        .groupby(["timestamp", "condition"])["co_scaled"]
        .mean()
        .unstack()
    )

    for condition in ["Inversion", "Non-inversion"]:
        if condition not in timestamp_df.columns:
            timestamp_df[condition] = np.nan

    timestamp_df = timestamp_df.rename(columns={
        "Inversion": "inversion_mean_co",
        "Non-inversion": "non_inversion_mean_co"
    }).reset_index()

    timestamp_df["difference_percent"] = (
        (
            timestamp_df["inversion_mean_co"]
            - timestamp_df["non_inversion_mean_co"]
        )
        / timestamp_df["non_inversion_mean_co"]
    ) * 100

    timestamp_df.to_csv(
        PROCESSED_DIR / "co_comparison_by_timestamp.csv",
        index=False
    )

    # CO comparison by geographical location

    location_df = (
        working
        .groupby(
            ["latitude", "longitude", "condition"]
        )["co_scaled"]
        .mean()
        .unstack()
    )

    for condition in ["Inversion", "Non-inversion"]:
        if condition not in location_df.columns:
            location_df[condition] = np.nan

    location_df = location_df.rename(columns={
        "Inversion": "inversion_mean_co",
        "Non-inversion": "non_inversion_mean_co"
    }).reset_index()

    location_df["difference_percent"] = (
        (
            location_df["inversion_mean_co"]
            - location_df["non_inversion_mean_co"]
        )
        / location_df["non_inversion_mean_co"]
    ) * 100

    location_df.to_csv(
        PROCESSED_DIR / "co_comparison_by_location.csv",
        index=False
    )

    # Spatial and temporal inversion data for Animation 2

    spatial_df = working[
        [
            "timestamp",
            "latitude",
            "longitude",
            "inversion_detected"
        ]
    ].copy()

    spatial_df.to_csv(
        PROCESSED_DIR / "inversion_spatial_temporal.csv",
        index=False
    )

    # Temperature-increase distribution for Graph 3

    strength_df = working[
        ["max_temperature_increase_k"]
    ].copy()

    strength_df.to_csv(
        PROCESSED_DIR / "inversion_strength_diagnostic.csv",
        index=False
    )

    return timestamp_df, location_df


# =====================================================
# 12. SAVE ANALYSIS RESULTS
# =====================================================

def save_outputs(
    df,
    statistics_df,
    outliers_df,
    groups_df,
    correlation_df
):
    """Export cleaned data and all numerical analysis results."""

    df.to_csv(
        PROCESSED_DIR / "cams_cleaned_dataset.csv",
        index=False
    )

    statistics_df.to_csv(
        PROCESSED_DIR / "statistical_summary.csv",
        index=False
    )

    outliers_df.to_csv(
        PROCESSED_DIR / "outlier_summary.csv",
        index=False
    )

    groups_df.to_csv(
        PROCESSED_DIR / "group_comparison.csv",
        index=False
    )

    correlation_df.to_csv(
        PROCESSED_DIR / "correlation_results.csv",
        index=False
    )

    print("\nOUTPUT FILES SAVED")
    print("Cleaned dataset: cams_cleaned_dataset.csv")
    print("Statistics: statistical_summary.csv")
    print("Outliers: outlier_summary.csv")
    print("Group comparison: group_comparison.csv")
    print("Correlation: correlation_results.csv")


# =====================================================
# 13. MAIN PIPELINE
# =====================================================

def main():

    ds_model, ds_surface = load_data()

    try:

        print("\nCAM S ENGINEERING DATA ANALYTICS")
        print("===================================")

        print("\nCalculating hybrid model-level pressure...")

        pressure = calculate_hybrid_pressure(
            ds_model,
            ds_surface
        )

        print("Detecting temperature inversions...")

        results = detect_inversions(
            ds_model,
            ds_surface,
            pressure
        )

        print("\nINVERSION VALIDATION")
        print(
            "Profiles with at least 2 valid levels:",
            int(results["valid_profiles"].sum())
        )

        print(
            "Detected inversion profiles:",
            int(
                np.sum(
                    results["inversion_detected"]
                    & results["valid_profiles"]
                )
            )
        )

        print(
            "Inversion threshold:",
            f"> {INVERSION_THRESHOLD_K} K"
        )

        print("\nBuilding profile dataset...")

        df = build_dataset(
            ds_model,
            ds_surface,
            pressure,
            results
        )

        print("Profiles before selected filters:", len(df))

        df = filter_dataset(df)

        df = clean_dataset(df)

        print("\nCalculating descriptive statistics...")

        statistics_df, outliers_df = calculate_statistics(df)

        print("\nComparing inversion groups...")

        groups_df = compare_groups(df)

        print("\nCalculating correlations...")

        correlation_df = calculate_correlation(df)

        print("\nPreparing visualization datasets...")

        prepare_visualization_data(df)

        save_outputs(
            df,
            statistics_df,
            outliers_df,
            groups_df,
            correlation_df
        )

        print("\nDESCRIPTIVE STATISTICS")
        print(statistics_df.to_string(index=False))

        print("\nOUTLIER SUMMARY")
        print(outliers_df.to_string(index=False))

        print("\nGROUP COMPARISON")
        print(groups_df.to_string(index=False))

        print("\nCORRELATION RESULTS")
        print(correlation_df.to_string(index=False))

        print("\nPIPELINE COMPLETED SUCCESSFULLY")
        print("Final observations:", len(df))

    finally:
        ds_model.close()
        ds_surface.close()


if __name__ == "__main__":
    main()
