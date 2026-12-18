import pandas as pd

data = pd.read_csv("dataset/ai4i2020.csv")

print("Dataset loaded successfully!")

print("\nFirst five rows:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns.tolist())