
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INVERSION_FILE = BASE_DIR / "data" / "processed" / "inversion_spatial_temporal.csv"
MODEL_FILE = BASE_DIR / "data" / "raw" / "data_mlev.nc"
SURFACE_FILE = BASE_DIR / "data" / "raw" / "data_sfc.nc"

OUTPUT_FILE = BASE_DIR / "data" / "processed" / "co_comparison_by_timestamp.csv"


# ==========================================
# 2. LOAD THE INVERSION DATA
# ==========================================

inversion_df = pd.read_csv(INVERSION_FILE)

inversion_df["timestamp"] = pd.to_datetime(inversion_df["timestamp"])

if inversion_df["inversion_detected"].dtype != bool:
    inversion_df["inversion_detected"] = (
        inversion_df["inversion_detected"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

if inversion_df["inversion_detected"].isna().any():
    raise ValueError("Invalid values found in inversion_detected column.")

print("Inversion data loaded successfully.")


# ==========================================
# 3. LOAD THE NETCDF FILES
# ==========================================

ds_m = xr.open_dataset(MODEL_FILE)
ds_s = xr.open_dataset(SURFACE_FILE)

co = ds_m["co"].values
temperature = ds_m["t"].values
surface_pressure = ds_s["sp"].values

times = pd.to_datetime(ds_m["valid_time"].values)
latitudes = ds_m["latitude"].values
longitudes = ds_m["longitude"].values

model_levels = ds_m["model_level"].values.astype(int)

print("NetCDF files loaded successfully.")
print("CO dimensions:", co.shape)
print("Temperature dimensions:", temperature.shape)
print("Surface pressure dimensions:", surface_pressure.shape)


# ==========================================
# 4. CALCULATE MODEL-LEVEL PRESSURE
# ==========================================

pv = np.asarray(ds_m["t"].attrs["GRIB_pv"])

number_of_half_levels = len(pv) // 2

a_coefficients = pv[:number_of_half_levels]
b_coefficients = pv[number_of_half_levels:]

half_level_pressure = (
    a_coefficients[None, :, None, None]
    + b_coefficients[None, :, None, None]
    * surface_pressure[:, None, :, :]
)

all_model_pressure = (
    half_level_pressure[:, :-1, :, :]
    + half_level_pressure[:, 1:, :, :]
) / 2

# Select the model levels actually included in the dataset.
model_pressure = all_model_pressure[:, model_levels - 1, :, :]

print("Model-level pressure calculated.")
print("Selected pressure dimensions:", model_pressure.shape)


# ==========================================
# 5. IDENTIFY VALID LEVELS
# ==========================================

valid = (
    (model_pressure <= surface_pressure[:, None, :, :])
    & np.isfinite(model_pressure)
    & np.isfinite(co)
    & np.isfinite(temperature)
)

# Reverse the vertical order so the nearest-surface
# model level is checked first.
valid_reversed = valid[:, ::-1, :, :]
co_reversed = co[:, ::-1, :, :]
pressure_reversed = model_pressure[:, ::-1, :, :]

valid_exists = valid_reversed.any(axis=1)

selected_index = valid_reversed.argmax(axis=1)

selected_co = np.take_along_axis(
    co_reversed,
    selected_index[:, None, :, :],
    axis=1
)[:, 0, :, :]

selected_pressure = np.take_along_axis(
    pressure_reversed,
    selected_index[:, None, :, :],
    axis=1
)[:, 0, :, :]

selected_co = np.where(valid_exists, selected_co, np.nan)
selected_pressure = np.where(valid_exists, selected_pressure, np.nan)


# ==========================================
# 6. CREATE THE CO DATAFRAME
# ==========================================

time_grid, lat_grid, lon_grid = np.meshgrid(
    times,
    latitudes,
    longitudes,
    indexing="ij"
)

co_df = pd.DataFrame({
    "timestamp": time_grid.ravel(),
    "latitude": lat_grid.ravel(),
    "longitude": lon_grid.ravel(),
    "selected_co_kg_kg": selected_co.ravel(),
    "selected_pressure_pa": selected_pressure.ravel()
})

co_df = co_df.dropna(subset=["selected_co_kg_kg"])

co_df["timestamp"] = pd.to_datetime(co_df["timestamp"])

# Scale CO values for easier numerical interpretation.
co_df["co_scaled"] = co_df["selected_co_kg_kg"] * 1e9


# ==========================================
# 7. MERGE CO AND INVERSION DATA
# ==========================================

df = pd.merge(
    inversion_df,
    co_df,
    on=["timestamp", "latitude", "longitude"],
    how="inner",
    validate="one_to_one"
)

print("\nMatched profiles:", len(df))

if df.empty:
    raise ValueError("No matching records found after merging.")

print("Merged dataset successfully.")


# ==========================================
# 8. COMPARE GROUPS PER TIMESTAMP
# ==========================================

results = []

for timestamp, group in df.groupby("timestamp"):

    inversion_group = group[
        group["inversion_detected"] == True
    ]

    non_inversion_group = group[
        group["inversion_detected"] == False
    ]

    # Compare only timestamps containing both groups.
    if len(inversion_group) > 0 and len(non_inversion_group) > 0:

        inversion_mean = inversion_group["co_scaled"].mean()
        non_inversion_mean = non_inversion_group["co_scaled"].mean()

        difference_percent = (
            (inversion_mean - non_inversion_mean)
            / non_inversion_mean
        ) * 100

        results.append({
            "timestamp": timestamp,
            "inversion_count": len(inversion_group),
            "non_inversion_count": len(non_inversion_group),
            "inversion_mean_co": inversion_mean,
            "non_inversion_mean_co": non_inversion_mean,
            "difference_percent": difference_percent
        })


# ==========================================
# 9. SAVE RESULTS
# ==========================================

comparison_df = pd.DataFrame(results)

if comparison_df.empty:
    raise ValueError(
        "No timestamps contained both inversion and non-inversion groups."
    )

comparison_df.to_csv(OUTPUT_FILE, index=False)

print("\nTimestamp comparison completed.")
print("Timestamps with both groups:", len(comparison_df))
print("\nFirst five results:")
print(comparison_df.head().to_string(index=False))


# ==========================================
# 10. SUMMARIZE THE RESULTS
# ==========================================

positive = (comparison_df["difference_percent"] > 0).sum()
negative = (comparison_df["difference_percent"] < 0).sum()
equal = (comparison_df["difference_percent"] == 0).sum()

print("\n========== SUMMARY ==========")

print("Total comparable timestamps:", len(comparison_df))
print("Higher CO during inversion:", positive)
print("Lower CO during inversion:", negative)
print("Equal CO:", equal)

print(
    "Mean percentage difference:",
    round(comparison_df["difference_percent"].mean(), 2),
    "%"
)

print(
    "Median percentage difference:",
    round(comparison_df["difference_percent"].median(), 2),
    "%"
)

print("\nSaved file:", OUTPUT_FILE)

ds_m.close()
ds_s.close()
