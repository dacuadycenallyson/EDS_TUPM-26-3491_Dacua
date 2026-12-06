
import xarray as xr
from pathlib import Path

files = [
    "data_mlev.nc",
    "data_plev.nc",
    "data_sfc.nc"
]

for filename in files:
    path = Path("data/raw") / filename

    print("\n" + "=" * 60)
    print(f"FILE: {filename}")
    print("=" * 60)

    try:
        with xr.open_dataset(path) as ds:
            print("\nDIMENSIONS:")
            print(ds.sizes)

            print("\nVARIABLES:")
            for name, var in ds.variables.items():
                print(
                    f"{name}: dimensions={var.dims}, "
                    f"shape={var.shape}, "
                    f"units={var.attrs.get('units', 'Not specified')}"
                )

            print("\nGLOBAL ATTRIBUTES:")
            print(ds.attrs)

    except Exception as e:
        print(f"ERROR: {e}")


print("\n" + "=" * 60)
print("HYBRID LEVEL METADATA")
print("=" * 60)

with xr.open_dataset("data/raw/data_mlev.nc") as ds:
    print("Model level values:")
    print(ds["model_level"].values)

    print("\nModel level attributes:")
    print(ds["model_level"].attrs)

    print("\nModel level encoding:")
    print(ds["model_level"].encoding)

    print("\nGRIB_pv:")
    print(ds.attrs.get("GRIB_pv", "Not found"))

