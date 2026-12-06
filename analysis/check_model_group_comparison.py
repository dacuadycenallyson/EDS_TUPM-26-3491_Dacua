
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import skew

# Load datasets
ds_m = xr.open_dataset("data/raw/data_mlev.nc")
ds_s = xr.open_dataset("data/raw/data_sfc.nc")

# Get hybrid-level coefficients
pv = np.asarray(ds_m["t"].attrs["GRIB_pv"])
a = pv[:61]
b = pv[61:]

# Get surface pressure
sp = ds_s["sp"].transpose(
    "valid_time", "latitude", "longitude"
).values

# Calculate pressure at half levels, then full levels
p_half = (
    a[None, :, None, None]
    + b[None, :, None, None] * sp[:, None, :, :]
)

p_full = 0.5 * (
    p_half[:, :-1, :, :]
    + p_half[:, 1:, :, :]
)

# Assign full model-level numbers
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

# Select the model levels available in the downloaded file
p = p_all.sel(model_level=ds_m.model_level).values
temperature = ds_m["t"].values
co = ds_m["co"].values

levels = ds_m.model_level.values

# A level is valid when it is above ground and has data
valid = (
    (p <= sp[:, None, :, :])
    & np.isfinite(p)
    & np.isfinite(temperature)
    & np.isfinite(co)
)

# Reverse levels: closest to surface first, then upward
p = p[:, ::-1, :, :]
temperature = temperature[:, ::-1, :, :]
co = co[:, ::-1, :, :]
valid = valid[:, ::-1, :, :]

# Detect inversion using adjacent valid levels
differences = temperature[:, 1:, :, :] - temperature[:, :-1, :, :]

valid_pairs = valid[:, 1:, :, :] & valid[:, :-1, :, :]

inversion = np.any(
    valid_pairs & (differences > 0.1),
    axis=1
)

# Find the closest-to-surface valid CO level
# The first valid level after reversing is the closest to the surface
has_valid_co = np.any(valid, axis=1)

first_valid_index = np.argmax(valid, axis=1)

near_surface_co = np.take_along_axis(
    co,
    first_valid_index[:, None, :, :],
    axis=1
)[:, 0, :, :]

near_surface_co = np.where(
    has_valid_co,
    near_surface_co,
    np.nan
)

# Create comparison table
df = pd.DataFrame({
    "co_near_surface_kg_kg": near_surface_co.flatten(),
    "inversion_detected": inversion.flatten()
})

df = df.dropna()

print("\nMODEL-LEVEL CO GROUP COMPARISON")
print("Total valid profiles:", len(df))
print("Inversion profiles:", int(df["inversion_detected"].sum()))
print("Non-inversion profiles:", int((~df["inversion_detected"]).sum()))

print("\nCO STATISTICS BY GROUP")

for group, group_df in df.groupby("inversion_detected"):
    values = (
    group_df["co_near_surface_kg_kg"]
    .to_numpy(dtype=np.float64) * 1e9
)

    label = "Inversion" if group else "Non-inversion"

    print(f"\n{label}")
    print("Count:", len(values))
    print("Mean:", np.mean(values))
    print("Median:", np.median(values))
    print("Standard deviation:", np.std(values, ddof=1))
    print("Variance:", np.var(values, ddof=1))
    print("Skewness:", skew(values, bias=False))

# Save preliminary comparison data
df.to_csv(
    "data/processed/model_level_group_comparison.csv",
    index=False
)

print("\nComparison file saved successfully.")

ds_m.close()
ds_s.close()
