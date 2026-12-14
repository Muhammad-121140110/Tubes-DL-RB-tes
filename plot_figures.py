import matplotlib.pyplot as plt
import pandas as pd

# --- Gambar 2: Kurva Train MSE vs Val MSE (log train.py, 15 epoch, seed=42) ---
epochs = list(range(1, 16))
train_mse = [
    0.1701, 0.1127, 0.0900, 0.0788, 0.0694,
    0.0625, 0.0565, 0.0521, 0.0485, 0.0456,
    0.0435, 0.0413, 0.0395, 0.0380, 0.0361,
]
val_mse = [
    0.2291, 0.3517, 0.3765, 0.3263, 0.3355,
    0.3565, 0.3608, 0.3632, 0.3948, 0.3518,
    0.4229, 0.4622, 0.5039, 0.4242, 0.5018,
]

plt.figure(figsize=(6.4, 3.8))
plt.plot(epochs, train_mse, marker="o", linewidth=1.8, label="Train MSE")
plt.plot(epochs, val_mse, marker="s", linewidth=1.8, label="Validation MSE")
plt.scatter([1], [0.2291], zorder=5, s=60, label="Best Val (Epoch 1: 0.2291)")
plt.title("Train vs. Validation MSE per Epoch (Exchange, S=96, O=96)")
plt.xlabel("Epoch")
plt.ylabel("MSE (Standardized)")
plt.xticks(epochs)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("fig2_train_val_loss.png", dpi=300)
plt.close()

# --- Gambar 3: Perbandingan Test MSE & Test MAE dari experiment_results.csv ---
df = pd.read_csv("experiment_results.csv")

x = range(len(df))
width = 0.36

plt.figure(figsize=(7.0, 4.0))
bars_mse = plt.bar([i - width / 2 for i in x], df["test_mse"], width=width, label="Test MSE")
bars_mae = plt.bar([i + width / 2 for i in x], df["test_mae"], width=width, label="Test MAE")

for b in bars_mse:
    h = b.get_height()
    plt.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.4f}", ha="center", va="bottom", fontsize=8)
for b in bars_mae:
    h = b.get_height()
    plt.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.4f}", ha="center", va="bottom", fontsize=8)

plt.title("Test MSE and MAE Across Experiments (Exchange)")
plt.xlabel("Experiment")
plt.ylabel("Error (Standardized)")
plt.xticks(list(x), df["experiment"], rotation=15, ha="right")
plt.grid(True, axis="y", linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("fig3_exp_comparison.png", dpi=300)
plt.close()

print("Selesai membuat fig2_train_val_loss.png dan fig3_exp_comparison.png")