
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

# ==========================================
# 1. LOAD DATASETS
# ==========================================

print("Loading datasets...")

inversion = pd.read_csv(
    "data/processed/inversion_spatial_temporal.csv"
)

ds_m = xr.open_dataset("data/raw/data_mlev.nc")
ds_s = xr.open_dataset("data/raw/data_sfc.nc")


# ==========================================
# 2. PREPARE SURFACE PRESSURE
# ==========================================

print("Preparing surface pressure...")

sp_data = ds_s["sp"].transpose(
    "valid_time",
    "latitude",
    "longitude"
)

sp_grid = np.asarray(sp_data.values, dtype=np.float64)

print("Surface pressure shape:", sp_grid.shape)

if sp_grid.shape != (248, 4, 4):
    raise ValueError(
        f"Unexpected surface pressure shape: {sp_grid.shape}"
    )


# ==========================================
# 3. CALCULATE MODEL-LEVEL PRESSURE
# ==========================================

print("Calculating model-level pressure...")

pv = np.array(ds_m["t"].attrs["GRIB_pv"])

a_coeff = pv[:61]
b_coeff = pv[61:]

half_level_pressure = (
    a_coeff[None, :, None, None]
    + b_coeff[None, :, None, None]
    * sp_grid[:, None, :, :]
)

# Calculate pressure for all 60 model levels
all_model_pressure = (
    half_level_pressure[:, :-1, :, :]
    + half_level_pressure[:, 1:, :, :]
) / 2

# Select only model levels available in the dataset
model_levels = ds_m["model_level"].values.astype(int)

model_pressure = all_model_pressure[
    :, model_levels - 1, :, :
]

model_pressure_hpa = model_pressure / 100

print("Available model levels:", model_levels)
print("Selected model pressure shape:", model_pressure.shape)


# ==========================================
# 4. SELECT NEAR-SURFACE CO
# ==========================================

print("Selecting near-surface CO values...")

co = ds_m["co"].values
temperature = ds_m["t"].values

print("\n--- DIMENSION CHECK ---")
print("model_pressure:", model_pressure.shape)
print("co:", co.shape)
print("temperature:", temperature.shape)
print("----------------------\n")

if not (
    model_pressure.shape == co.shape == temperature.shape
):
    raise ValueError(
        "Pressure, CO, and temperature dimensions do not match."
    )

valid = (
    (model_pressure <= sp_grid[:, None, :, :])
    & np.isfinite(model_pressure)
    & np.isfinite(co)
    & np.isfinite(temperature)
)

# Reverse vertical order so surface-nearest
# levels come first.

valid = valid[:, ::-1, :, :]
co = co[:, ::-1, :, :]
model_pressure_hpa = model_pressure_hpa[:, ::-1, :, :]

has_valid = np.any(valid, axis=1)

selected_index = np.argmax(valid, axis=1)

selected_co = np.take_along_axis(
    co,
    selected_index[:, None, :, :],
    axis=1
)[:, 0, :, :]

selected_pressure = np.take_along_axis(
    model_pressure_hpa,
    selected_index[:, None, :, :],
    axis=1
)[:, 0, :, :]

selected_co = np.where(
    has_valid,
    selected_co,
    np.nan
)

selected_pressure = np.where(
    has_valid,
    selected_pressure,
    np.nan
)


# ==========================================
# 5. CREATE CO DATAFRAME
# ==========================================

print("Preparing CO dataframe...")

times = pd.to_datetime(ds_m["valid_time"].values)
latitudes = ds_m["latitude"].values
longitudes = ds_m["longitude"].values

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
    "selected_pressure_hpa": selected_pressure.ravel()
})

co_df = co_df.dropna(
    subset=["selected_co_kg_kg"]
)


# ==========================================
# 6. STANDARDIZE DATA TYPES
# ==========================================

print("Standardizing timestamps and coordinates...")

inversion["timestamp"] = pd.to_datetime(
    inversion["timestamp"]
)

co_df["timestamp"] = pd.to_datetime(
    co_df["timestamp"]
)

for column in ["latitude", "longitude"]:
    inversion[column] = inversion[column].astype(float)
    co_df[column] = co_df[column].astype(float)


# ==========================================
# 7. MERGE DATASETS
# ==========================================

print("Matching inversion and CO records...")

df = inversion.merge(
    co_df,
    on=["timestamp", "latitude", "longitude"],
    how="inner",
    validate="one_to_one"
)

df["co_scaled"] = (
    df["selected_co_kg_kg"] * 1e9
)

print("\nTOTAL MATCHED PROFILES:", len(df))


# ==========================================
# 8. COMPARE CO BY LOCATION
# ==========================================

print("\nCO COMPARISON WITHIN EACH GRID LOCATION")

results = []

for (lat, lon), group in df.groupby(
    ["latitude", "longitude"]
):

    inversion_co = group.loc[
        group["inversion_detected"] == True,
        "co_scaled"
    ]

    non_inversion_co = group.loc[
        group["inversion_detected"] == False,
        "co_scaled"
    ]

    if len(inversion_co) == 0 or len(non_inversion_co) == 0:
        continue

    inversion_mean = inversion_co.mean()
    non_inversion_mean = non_inversion_co.mean()

    difference = (
        (inversion_mean - non_inversion_mean)
        / non_inversion_mean
    ) * 100

    results.append({
        "latitude": lat,
        "longitude": lon,
        "inversion_count": len(inversion_co),
        "non_inversion_count": len(non_inversion_co),
        "inversion_mean_co": inversion_mean,
        "non_inversion_mean_co": non_inversion_mean,
        "difference_percent": difference
    })

result_df = pd.DataFrame(results)


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

if result_df.empty:

    print("No locations contain both comparison groups.")

else:

    print(result_df.to_string(index=False))

    print("\nSUMMARY")

    print(
        "Locations with both groups:",
        len(result_df)
    )

    print(
        "Locations with higher inversion-group CO:",
        (result_df["difference_percent"] > 0).sum()
    )

    print(
        "Locations with lower inversion-group CO:",
        (result_df["difference_percent"] < 0).sum()
    )


# ==========================================
# 10. SAVE RESULTS
# ==========================================

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

result_df.to_csv(
    "data/processed/co_comparison_by_location.csv",
    index=False
)

print(
    "\nResults saved to "
    "data/processed/co_comparison_by_location.csv"
)


# ==========================================
# 11. CLOSE DATASETS
# ==========================================

ds_m.close()
ds_s.close()

print("\nAnalysis completed.")
