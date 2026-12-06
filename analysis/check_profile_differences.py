
import xarray as xr
import numpy as np
import pandas as pd
from scipy.stats import skew

# Check CO skewness using scaled values
df = pd.read_csv("data/processed/cams_cleaned_dataset.csv")
co_scaled = df["co_925_kg_kg"] * 1e9

print("SCALED CO SKEWNESS")
print("Pandas:", co_scaled.skew())
print("SciPy:", skew(co_scaled, bias=False))

# Inspect temperature differences by atmospheric layer
ds = xr.open_dataset("data/raw/data_plev.nc")

levels = [925, 900, 850, 800, 700]
temp = ds["t"].sel(pressure_level=levels)

values = temp.values
differences = np.diff(values, axis=1)

print("\nTEMPERATURE INCREASE BY LAYER")

for i in range(len(levels) - 1):
    layer = differences[:, i, :, :]
    valid = np.isfinite(layer)
    valid_values = layer[valid]

    print(f"\n{levels[i]} to {levels[i+1]} hPa")
    print("Valid observations:", len(valid_values))
    print("Temperature increases > 0 K:", np.sum(valid_values > 0))
    print("Temperature increases > 0.1 K:", np.sum(valid_values > 0.1))
    print("Temperature increases > 0.5 K:", np.sum(valid_values > 0.5))
    print("Maximum difference:", np.max(valid_values))

ds.close()
