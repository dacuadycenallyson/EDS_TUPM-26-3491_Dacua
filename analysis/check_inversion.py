
import pandas as pd

df = pd.read_csv(
    "data/processed/cams_cleaned_dataset.csv"
)

print("INVERSION COUNT")
print(df["inversion_detected"].value_counts())

print("\nINVERSION OBSERVATION")
print(
    df[df["inversion_detected"] == True].to_string(
        index=False
    )
)

print("\nCO DISTRIBUTION")
print(df["co_925_kg_kg"].describe())

print("\nUNIQUE CO VALUES")
print(df["co_925_kg_kg"].nunique())

print("\nCO SKEWNESS")
print(df["co_925_kg_kg"].skew())
