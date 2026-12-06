
import numpy as np
import pandas as pd
import xarray as xr

ds_m = xr.open_dataset("data/raw/data_mlev.nc")
ds_s = xr.open_dataset("data/raw/data_sfc.nc")

# Hybrid coefficients
pv = np.asarray(ds_m["t"].attrs["GRIB_pv"])
a = pv[:61]
b = pv[61:]

sp = ds_s["sp"].transpose(
    "valid_time", "latitude", "longitude"
).values

# Calculate full-level pressure
p_half = (
    a[None, :, None, None]
    + b[None, :, None, None] * sp[:, None, :, :]
)

p_full = 0.5 * (
    p_half[:, :-1, :, :]
    + p_half[:, 1:, :, :]
)

p_all = xr.DataArray(
    p_full,
    dims=("valid_time", "model_level", "latitude", "longitude"),
    coords={
        "valid_time": ds_m.valid_time,
        "model_level": np.arange(1, 61),
        "latitude": ds_m.latitude,
        "longitude": ds_m.longitude,
    }
)

p = p_all.sel(model_level=ds_m.model_level).values
temp = ds_m["t"].values

# Identify valid levels
valid = (
    (p <= sp[:, None, :, :])
    & np.isfinite(p)
    & np.isfinite(temp)
)

# Reverse: surface to upper atmosphere
temp = temp[:, ::-1, :, :]
valid = valid[:, ::-1, :, :]

# Calculate adjacent-level temperature differences
differences = temp[:, 1:, :, :] - temp[:, :-1, :, :]
valid_pairs = valid[:, 1:, :, :] & valid[:, :-1, :, :]

differences = np.where(valid_pairs, differences, np.nan)

# Maximum temperature increase per profile
max_increase = np.nanmax(differences, axis=1)

# Create coordinates for every profile
times = np.broadcast_to(
    ds_m.valid_time.values[:, None, None],
    max_increase.shape
)

latitudes = np.broadcast_to(
    ds_m.latitude.values[None, :, None],
    max_increase.shape
)

longitudes = np.broadcast_to(
    ds_m.longitude.values[None, None, :],
    max_increase.shape
)

df = pd.DataFrame({
    "timestamp": times.flatten(),
    "latitude": latitudes.flatten(),
    "longitude": longitudes.flatten(),
    "max_increase_k": max_increase.flatten()
})

df = df.dropna()

# Working threshold
df["inversion_detected"] = df["max_increase_k"] > 0.1

print("\nSPATIAL AND TEMPORAL DISTRIBUTION")
print("Total profiles:", len(df))

print("\nINVERSION COUNTS BY GRID LOCATION")

location_summary = (
    df.groupby(["latitude", "longitude"])
    ["inversion_detected"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

location_summary["inversion_percentage"] = (
    location_summary["mean"] * 100
)

print(location_summary.to_string(index=False))

print("\nINVERSION COUNTS BY DATE")

df["date"] = pd.to_datetime(df["timestamp"]).dt.date

daily_summary = (
    df.groupby("date")["inversion_detected"]
    .agg(["count", "sum", "mean"])
)

daily_summary["inversion_percentage"] = (
    daily_summary["mean"] * 100
)

print(daily_summary.to_string())

# Save results
df.to_csv(
    "data/processed/inversion_spatial_temporal.csv",
    index=False
)

location_summary.to_csv(
    "data/processed/inversion_by_location.csv",
    index=False
)

daily_summary.to_csv(
    "data/processed/inversion_by_date.csv"
)

print("\nDiagnostic files saved successfully.")

ds_m.close()
ds_s.close()
