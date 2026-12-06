
import numpy as np
import pandas as pd
import xarray as xr

ds_m = xr.open_dataset("data/raw/data_mlev.nc")
ds_s = xr.open_dataset("data/raw/data_sfc.nc")

# Hybrid-level coefficients
pv = np.asarray(ds_m["t"].attrs["GRIB_pv"])
a = pv[:61]
b = pv[61:]

sp = ds_s["sp"].transpose(
    "valid_time", "latitude", "longitude"
).values

# Calculate full-level pressures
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

# Valid atmospheric levels
valid = (
    (p <= sp[:, None, :, :])
    & np.isfinite(p)
    & np.isfinite(temp)
)

# Surface to upper atmosphere
temp = temp[:, ::-1, :, :]
valid = valid[:, ::-1, :, :]

# Temperature differences between adjacent valid levels
differences = temp[:, 1:, :, :] - temp[:, :-1, :, :]
valid_pairs = valid[:, 1:, :, :] & valid[:, :-1, :, :]

differences = np.where(valid_pairs, differences, np.nan)

# Maximum positive temperature increase per profile
max_increase = np.nanmax(differences, axis=1)

df = pd.DataFrame({
    "max_temperature_increase_k": max_increase.flatten()
})

df = df.dropna()

print("\nINVERSION STRENGTH VALIDATION")
print("Total profiles:", len(df))

print("\nMAXIMUM TEMPERATURE INCREASE STATISTICS")
print(df["max_temperature_increase_k"].describe())

print("\nPROFILE COUNTS BY THRESHOLD")

for threshold in [0, 0.1, 0.2, 0.3, 0.5]:
    count = (
        df["max_temperature_increase_k"] > threshold
    ).sum()

    print(f"Above {threshold} K: {count}")

print("\nINVERSION STRENGTH FILE SAVED")

df.to_csv(
    "data/processed/inversion_strength_diagnostic.csv",
    index=False
)

ds_m.close()
ds_s.close()
