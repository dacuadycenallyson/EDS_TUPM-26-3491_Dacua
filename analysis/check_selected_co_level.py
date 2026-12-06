
import numpy as np
import pandas as pd
import xarray as xr

# Load datasets
ds_m = xr.open_dataset("data/raw/data_mlev.nc")
ds_s = xr.open_dataset("data/raw/data_sfc.nc")

# Extract hybrid-level coefficients
pv = np.asarray(ds_m["t"].attrs["GRIB_pv"])
a = pv[:61]
b = pv[61:]

# Surface pressure
sp = ds_s["sp"].transpose(
    "valid_time", "latitude", "longitude"
).values

# Calculate pressure at half levels
p_half = (
    a[None, :, None, None]
    + b[None, :, None, None] * sp[:, None, :, :]
)

# Calculate full-level pressure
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

# Select available model levels
p = p_all.sel(model_level=ds_m.model_level).values
temperature = ds_m["t"].values
co = ds_m["co"].values

levels = ds_m.model_level.values

# Identify valid levels above ground
valid = (
    (p <= sp[:, None, :, :])
    & np.isfinite(p)
    & np.isfinite(temperature)
    & np.isfinite(co)
)

# Reverse order: surface to upper atmosphere
p = p[:, ::-1, :, :]
co = co[:, ::-1, :, :]
valid = valid[:, ::-1, :, :]

reversed_levels = levels[::-1]

# Find closest-to-surface valid level
has_valid = np.any(valid, axis=1)
selected_index = np.argmax(valid, axis=1)

selected_pressure = np.take_along_axis(
    p,
    selected_index[:, None, :, :],
    axis=1
)[:, 0, :, :]

selected_co = np.take_along_axis(
    co,
    selected_index[:, None, :, :],
    axis=1
)[:, 0, :, :]

selected_level = reversed_levels[selected_index]

# Build diagnostic table
df = pd.DataFrame({
    "timestamp": np.broadcast_to(
        ds_m.valid_time.values[:, None, None],
        selected_level.shape
    ).flatten(),
    "selected_model_level": selected_level.flatten(),
    "selected_pressure_hpa": (
        selected_pressure.flatten() / 100
    ),
    "selected_co_kg_kg": selected_co.flatten()
})

df = df[has_valid.flatten()].copy()
df = df.dropna()

print("\nSELECTED CO LEVEL VALIDATION")
print("Total valid profiles:", len(df))

print("\nSELECTED MODEL LEVEL COUNTS")
print(df["selected_model_level"].value_counts().sort_index())

print("\nSELECTED PRESSURE STATISTICS (hPa)")
print(df["selected_pressure_hpa"].describe())

print("\nSELECTED MODEL LEVEL BY PRESSURE")
print(
    df.groupby("selected_model_level")[
        "selected_pressure_hpa"
    ].agg(["count", "min", "median", "max"])
)

print("\nCO VALUE CHECK (kg/kg)")
print(df["selected_co_kg_kg"].describe())

# Save diagnostic output
df.to_csv(
    "data/processed/selected_co_level_diagnostic.csv",
    index=False
)

print("\nDiagnostic file saved successfully.")

ds_m.close()
ds_s.close()
