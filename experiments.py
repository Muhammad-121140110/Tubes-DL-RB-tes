import csv
import os
import random
import numpy as np
import torch
import torch.nn as nn

from data import get_dataloaders
from model import NonStationaryTransformer


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    n_batches = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x)
        mse = criterion(preds, y).item()
        mae = torch.mean(torch.abs(preds - y)).item()
        total_mse += mse
        total_mae += mae
        n_batches += 1

    if n_batches == 0:
        return float("nan"), float("nan")
    return total_mse / n_batches, total_mae / n_batches


def run_single_experiment(
    name: str,
    csv_path: str,
    seq_len: int = 96,
    pred_len: int = 96,
    proj_hidden: int = 128,
    lr: float = 1e-4,
    epochs: int = 15,
    batch_size: int = 32,
    seed: int = 42,
    save_dir: str = "checkpoints",
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, stats = get_dataloaders(
        csv_path=csv_path,
        seq_len=seq_len,
        pred_len=pred_len,
        batch_size=batch_size,
        seed=seed,
        scale=True,
    )

    model = NonStationaryTransformer(
        n_vars=stats["n_vars"],
        seq_len=seq_len,
        pred_len=pred_len,
        d_model=128,
        n_heads=4,
        e_layers=2,
        d_layers=1,
        d_ff=256,
        proj_hidden=proj_hidden,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    os.makedirs(save_dir, exist_ok=True)
    best_val_mse = float("inf")
    ckpt_path = os.path.join(save_dir, f"{name}_seed{seed}.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

        val_mse, _ = evaluate(model, val_loader, criterion, device)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_mse, test_mae = evaluate(model, test_loader, criterion, device)

    result = {
        "experiment": name,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "proj_hidden": proj_hidden,
        "lr": lr,
        "epochs": epochs,
        "best_val_mse": round(best_val_mse, 6),
        "test_mse": round(test_mse, 6),
        "test_mae": round(test_mae, 6),
    }
    print(
        f"[{name}] pred_len={pred_len} | proj_hidden={proj_hidden} | lr={lr} "
        f"-> Best Val MSE: {best_val_mse:.4f} | Test MSE: {test_mse:.4f} | Test MAE: {test_mae:.4f}"
    )
    return result


def main():
    csv_path = "data/exchange_rate.txt.gz"
    configs = [
        {"name": "repro_base_96", "pred_len": 96, "proj_hidden": 128, "lr": 1e-4, "epochs": 15},
        {"name": "exp1_proj256_96", "pred_len": 96, "proj_hidden": 256, "lr": 1e-4, "epochs": 15},
        {"name": "exp2_lr5e4_96", "pred_len": 96, "proj_hidden": 128, "lr": 5e-4, "epochs": 15},
        {"name": "exp3_pred192", "pred_len": 192, "proj_hidden": 128, "lr": 1e-4, "epochs": 15},
    ]

    results = []
    for cfg in configs:
        res = run_single_experiment(
            name=cfg["name"],
            csv_path=csv_path,
            pred_len=cfg["pred_len"],
            proj_hidden=cfg["proj_hidden"],
            lr=cfg["lr"],
            epochs=cfg["epochs"],
            seed=42,
        )
        results.append(res)

    out_csv = "experiment_results.csv"
    with open(out_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSemua eksperimen selesai. Ringkasan tersimpan di: {out_csv}")


if __name__ == "__main__":
    main()