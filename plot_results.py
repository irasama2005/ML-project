
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/test_predictions.csv")

# Plot actual vs predicted RUL
plt.figure(figsize=(10, 6))
plt.plot(df["engine_id"], df["actual_rul"], marker="o",
         label="Actual RUL")
plt.plot(df["engine_id"], df["predicted_rul"], marker="x",
         label="Predicted RUL")

plt.xlabel("Test engine index")
plt.ylabel("Remaining Useful Life (cycles)")
plt.title("Actual vs Predicted RUL — NASA C-MAPSS FD001")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("data/rul_predictions.png", dpi=300)
plt.show()

print("Graph saved to data/rul_predictions.png")

