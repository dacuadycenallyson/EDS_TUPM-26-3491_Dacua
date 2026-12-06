
import xarray as xr
import numpy as np

with xr.open_dataset("data/raw/data_plev.nc") as plev, \
     xr.open_dataset("data/raw/data_sfc.nc") as sfc:

    pressure = plev["pressure_level"].values
    surface_pressure = sfc["sp"] / 100  # Pa to hPa

    print("PRESSURE LEVELS (hPa):")
    print(pressure)

    print("\nSURFACE PRESSURE (hPa):")
    print("Minimum:", float(surface_pressure.min()))
    print("Maximum:", float(surface_pressure.max()))

    print("\nVALID DATA COUNTS PER LEVEL:")

    for level in pressure:
        valid = surface_pressure >= level
        print(
            f"{level:.0f} hPa: "
            f"{int(valid.sum())} valid grid-time observations"
        )

    temperature = plev["t"]

    print("\nTEMPERATURE RANGE PER LEVEL (K):")

    for level in pressure:
        values = temperature.sel(pressure_level=level)
        print(
            f"{level:.0f} hPa: "
            f"{float(values.min()):.2f} to "
            f"{float(values.max()):.2f}"
        )
