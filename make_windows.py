
from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path("data/train_FD001_prepared.csv")
OUTPUT_PATH = Path("data/windows_FD001.npy")
WINDOW_SIZE = 30

df = pd.read_csv(DATA_PATH)

sensor_columns = [f"sensor_{i}" for i in range(1, 22)]
windows = []

# Keep each engine's time series separate
for engine_id, engine_data in df.groupby("engine_id"):
    engine_data = engine_data.sort_values("cycle")
    sensor_values = engine_data[sensor_columns].to_numpy(
        dtype=np.float32
    )

    # Create one window for every 30 consecutive cycles
    for end in range(WINDOW_SIZE, len(sensor_values) + 1):
        window = sensor_values[end - WINDOW_SIZE:end]
        windows.append(window)

windows = np.stack(windows)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
np.save(OUTPUT_PATH, windows)

print("Windows created successfully!")
print("Number of windows:", len(windows))
print("Window shape:", windows.shape)
print("Saved to:", OUTPUT_PATH)
