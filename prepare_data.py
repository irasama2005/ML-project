
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Project paths
DATA_PATH = Path("data/train_FD001.txt")

# Column names in the NASA C-MAPSS dataset
columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load the dataset
df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None)
df.columns = columns

print("Dataset shape:", df.shape)
print("Number of engines:", df["engine_id"].nunique())

# Select sensor columns
sensor_columns = [f"sensor_{i}" for i in range(1, 22)]

# Scale sensor readings
scaler = StandardScaler()
df[sensor_columns] = scaler.fit_transform(df[sensor_columns])

# Save the prepared data
output_path = Path("data/train_FD001_prepared.csv")
df.to_csv(output_path, index=False)

print("Prepared data saved to:", output_path)
print("\nFirst five rows:")
print(df.head())
