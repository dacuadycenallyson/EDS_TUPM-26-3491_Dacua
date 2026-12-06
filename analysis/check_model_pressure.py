
import xarray as xr
import numpy as np

ds_m = xr.open_dataset("data/raw/data_mlev.nc")
ds_s = xr.open_dataset("data/raw/data_sfc.nc")

try:
    # Retrieve hybrid coefficients
    pv = np.asarray(ds_m["t"].attrs["GRIB_pv"], dtype=float)

    if len(pv) != 122:
        raise ValueError(f"Expected 122 coefficients, got {len(pv)}")

    a = pv[:61]
    b = pv[61:]

    # Surface pressure in Pa
    sp = ds_s["sp"]

    a_da = xr.DataArray(a, dims=["half_level"])
    b_da = xr.DataArray(b, dims=["half_level"])

    # Pressure at 61 half-levels
    p_half = a_da + b_da * sp

    # Average adjacent half-level pressures
    upper = p_half.isel(half_level=slice(0, 60))
    lower = p_half.isel(half_level=slice(1, 61))

    upper = upper.assign_coords(half_level=np.arange(1, 61))
    lower = lower.assign_coords(half_level=np.arange(1, 61))

    p_full = (upper + lower) / 2

    # Rename and arrange dimensions correctly
    p_full = p_full.rename({"half_level": "model_level"})
    p_full = p_full.transpose(
        "valid_time",
        "model_level",
        "latitude",
        "longitude"
    )

    # Select the model levels available in our downloaded file
    selected = p_full.sel(model_level=ds_m.model_level)

    # Convert Pa to hPa
    selected_hpa = selected / 100

    print("MODEL-LEVEL PRESSURE SUMMARY")
    print(
        selected_hpa.mean(
            dim=["valid_time", "latitude", "longitude"]
        ).to_series()
    )

    print("\nPRESSURE RANGE PER MODEL LEVEL")

    for level in ds_m.model_level.values:
        values = selected_hpa.sel(
            model_level=level
        ).values

        print(
            f"Level {int(level)}: "
            f"min={np.nanmin(values):.2f} hPa, "
            f"max={np.nanmax(values):.2f} hPa"
        )

    mean_pressure = selected_hpa.mean(
        dim=["valid_time", "latitude", "longitude"]
    ).values

    print("\nCHECK PRESSURE ORDER")
    print(
        "Pressure increases with model-level number:",
        np.all(np.diff(mean_pressure) > 0)
    )

finally:
    ds_m.close()
    ds_s.close()
