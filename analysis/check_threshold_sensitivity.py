
import pandas as pd
import numpy as np

# Load the two diagnostic files
strength = pd.read_csv(
    "data/processed/inversion_strength_diagnostic.csv"
)

co_data = pd.read_csv(
    "data/processed/selected_co_level_diagnostic.csv"
)

# Confirm that both files contain matching profile counts
if len(strength) != len(co_data):
    raise ValueError("The two files have different row counts.")

# Combine the data in their original profile order
df = pd.DataFrame({
    "max_increase_k": strength[
        "max_temperature_increase_k"
    ].to_numpy(dtype=np.float64),

    "co_kg_kg": co_data[
        "selected_co_kg_kg"
    ].to_numpy(dtype=np.float64)
})

df = df.dropna()

print("\nTHRESHOLD SENSITIVITY ANALYSIS")
print("Total valid profiles:", len(df))

for threshold in [0.0, 0.1, 0.2, 0.3, 0.5]:

    inversion = df["max_increase_k"] > threshold

    inversion_co = df.loc[
        inversion, "co_kg_kg"
    ] * 1e9

    non_inversion_co = df.loc[
        ~inversion, "co_kg_kg"
    ] * 1e9

    inversion_mean = inversion_co.mean()
    non_inversion_mean = non_inversion_co.mean()

    difference_percent = (
        (inversion_mean - non_inversion_mean)
        / non_inversion_mean
    ) * 100

    print(f"\nThreshold: > {threshold} K")
    print("Inversion count:", len(inversion_co))
    print("Non-inversion count:", len(non_inversion_co))
    print("Inversion mean CO:", inversion_mean)
    print("Non-inversion mean CO:", non_inversion_mean)
    print("Mean difference (%):", difference_percent)

print("\nAnalysis completed.")
