import pandas as pd

data = pd.read_csv("dataset/ai4i2020.csv")

print("DATASET INFORMATION")
print(data.info())

print("\nMISSING VALUES")
print(data.isnull().sum())

print("\nMACHINE FAILURE COUNTS")
print(data["Machine failure"].value_counts())

print("\nFAILURE PERCENTAGE")
print(data["Machine failure"].value_counts(normalize=True) * 100)