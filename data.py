import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader


class TimeSeriesWindowDataset(Dataset):
    def __init__(self, data: np.ndarray, seq_len: int = 96, pred_len: int = 96):
        self.data = data.astype(np.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.max_idx = len(self.data) - self.seq_len - self.pred_len + 1

    def __len__(self):
        return max(0, self.max_idx)

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)


def _read_table_auto(file_path: str, has_header: bool = True):
    header_arg = 0 if has_header else None
    try:
        return pd.read_csv(file_path, sep=None, engine="python", header=header_arg)
    except Exception:
        return pd.read_csv(file_path, header=header_arg)


def load_or_generate_exchange(
    csv_path: str = None,
    n_vars: int = 8,
    total_rows: int = 7588,
    seed: int = 42,
):
    if csv_path:
        df = _read_table_auto(csv_path, has_header=True)
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] == 0:
            df = _read_table_auto(csv_path, has_header=False)
            numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] == 0:
            raise ValueError("Tidak ditemukan kolom numerik pada file dataset.")
        return numeric_df.values.astype(np.float32)

    rng = np.random.default_rng(seed)
    t = np.linspace(0, 60 * np.pi, total_rows, dtype=np.float32)[:, None]
    freqs = np.linspace(0.5, 2.5, n_vars, dtype=np.float32)[None, :]
    trend = (
        np.linspace(0.0, 2.0, total_rows, dtype=np.float32)[:, None]
        * np.linspace(0.5, 1.5, n_vars, dtype=np.float32)[None, :]
    )
    seasonal = np.sin(t * freqs) + 0.4 * np.cos(t * freqs * 0.5)
    noise = rng.normal(0.0, 0.25, size=(total_rows, n_vars)).astype(np.float32)
    return (trend + seasonal + noise).astype(np.float32)


def get_dataloaders(
    csv_path: str = None,
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 32,
    splits: tuple = (0.7, 0.1, 0.2),
    seed: int = 42,
    scale: bool = True,
):
    raw_series = load_or_generate_exchange(csv_path=csv_path, seed=seed)
    n_total, n_vars = raw_series.shape

    train_end = int(n_total * splits[0])
    val_end = train_end + int(n_total * splits[1])

    train_raw = raw_series[:train_end]
    val_raw = raw_series[max(0, train_end - seq_len) : val_end]
    test_raw = raw_series[max(0, val_end - seq_len) :]

    scaler = None
    if scale:
        scaler = StandardScaler()
        scaler.fit(train_raw)
        train_data = scaler.transform(train_raw).astype(np.float32)
        val_data = scaler.transform(val_raw).astype(np.float32)
        test_data = scaler.transform(test_raw).astype(np.float32)
    else:
        train_data = train_raw.astype(np.float32)
        val_data = val_raw.astype(np.float32)
        test_data = test_raw.astype(np.float32)

    train_ds = TimeSeriesWindowDataset(train_data, seq_len=seq_len, pred_len=pred_len)
    val_ds = TimeSeriesWindowDataset(val_data, seq_len=seq_len, pred_len=pred_len)
    test_ds = TimeSeriesWindowDataset(test_data, seq_len=seq_len, pred_len=pred_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    stats = {"n_vars": n_vars, "n_total": n_total, "scaler": scaler}
    return train_loader, val_loader, test_loader, stats