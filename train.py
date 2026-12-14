import argparse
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


def main():
    parser = argparse.ArgumentParser(description="Reimplementasi Non-stationary Transformers")
    parser.add_argument("--csv_path", type=str, default=None, help="Path ke file CSV dataset Exchange")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--proj_hidden", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan device: {device}")

    train_loader, val_loader, test_loader, stats = get_dataloaders(
        csv_path=args.csv_path,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    model = NonStationaryTransformer(
        n_vars=stats["n_vars"],
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_layers=args.d_layers,
        d_ff=args.d_ff,
        proj_hidden=args.proj_hidden,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)
    best_val_mse = float("inf")
    best_path = os.path.join(args.save_dir, f"best_model_seed{args.seed}.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        n_train = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_train += 1

        val_mse, val_mae = evaluate(model, val_loader, criterion, device)
        avg_train_loss = train_loss / max(1, n_train)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(model.state_dict(), best_path)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train MSE: {avg_train_loss:.4f} | "
            f"Val MSE: {val_mse:.4f} | Val MAE: {val_mae:.4f}"
        )

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_mse, test_mae = evaluate(model, test_loader, criterion, device)
    print(f"\nHasil Evaluasi Test Set ({best_path}) -> MSE: {test_mse:.4f} | MAE: {test_mae:.4f}")


if __name__ == "__main__":
    main()