
import pandas as pd
from scipy.stats import skew

df = pd.read_csv(
    "data/processed/cams_cleaned_dataset.csv"
)

co = df["co_925_kg_kg"]

print("CO SKEWNESS VERIFICATION")
print("Pandas skew:", repr(co.skew()))
print("SciPy skew:", repr(skew(co, bias=False)))
print("Unique values:", co.nunique())
print("Standard deviation:", repr(co.std()))
print("First 10 values:")
print(co.head(10).to_string(index=False))

print("\nINVERSION GROUP CHECK")
print(df["inversion_detected"].value_counts())

print("\nTEMPERATURE PROFILE DATA CHECK")
import xarray as xr

ds = xr.open_dataset("data/raw/data_plev.nc")
temperature = ds["t"].sel(
    pressure_level=[925, 900, 850, 800, 700]
)

print(temperature.mean(dim=["valid_time", "latitude", "longitude"]).to_series())

ds.close()
