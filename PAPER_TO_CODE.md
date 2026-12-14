# PAPER_TO_CODE.md — Non-stationary Transformers

Dokumen ini memetakan konsep, persamaan matematis, dan protokol eksperimen pada paper:
> Yong Liu, Haixu Wu, Jianmin Wang, dan Mingsheng Long, *"Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting"*, NeurIPS 2022.

Target pengaturan utama yang dipetakan: **Multivariate forecasting** pada dataset **Exchange** dengan `seq_len` ($S$) = `96` dan `pred_len` ($O$) = `96` (target benchmark Tabel 2 paper: **MSE = `0.111`**, **MAE = `0.237`**).

---

## 1. Pemetaan Data, Split, Standarisasi, dan Windowing (Bagian 4 & Tabel 1–2)

| Aspek di Paper | Lokasi di Paper | Implementasi di Kode | Catatan & Penyesuaian |
| :--- | :--- | :--- | :--- |
| Dataset & jumlah variabel | Bagian 4, Tabel 1 | `data.py` $\rightarrow$ `load_or_generate_exchange()` | Exchange memiliki 8 variabel dan 7.588 observasi harian (ADF `-1.889`); jika `csv_path` kosong, dibuat data sintetis non-stasioner untuk uji alur. |
| Pembagian *chronological split* (`7:1:2`) | Bagian 4 | `data.py` $\rightarrow$ `get_dataloaders()` | Dibagi berurutan (`train` 70%, `val` 10%, `test` 20%) tanpa *shuffle* antar waktu; window `val` dan `test` diawali `seq_len` langkah sebelumnya agar window awal tetap lengkap. |
| Standarisasi fitur (*train-only fit*) | Bagian 4 | `data.py` $\rightarrow$ `get_dataloaders()` (`StandardScaler`) | `StandardScaler` di-*fit* pada `train_raw` saja lalu di-*transform* ke `train_raw`, `val_raw`, dan `test_raw` agar tidak terjadi *data leakage* dan metrik berada pada skala yang sebanding dengan Tabel 2 paper. |
| *Sliding window* input $S$ dan target $O$ | Bagian 3.1–3.2, Tabel 2 | `data.py` $\rightarrow$ `TimeSeriesWindowDataset` | Mengambil window `(seq_len, n_vars)` sebagai `x` dan `(pred_len, n_vars)` sebagai `y` (default `96` dan `96`). |

---

## 2. Pemetaan Arsitektur & Persamaan Matematis (Bagian 3)

| Konsep / Persamaan di Paper | Lokasi di Paper | Implementasi di Kode | Catatan Teknis |
| :--- | :--- | :--- | :--- |
| **Normalization** ($\mu_x, \sigma_x, x'$) — Persamaan (1) | Bagian 3.1 | `model.py` $\rightarrow$ `NonStationaryTransformer.forward()` | Menghitung `mean_x` dan `std_x` per window sepanjang dimensi waktu (`dim=1`) tanpa parameter belajar tambahan. |
| **De-normalization** ($\hat{y} = \sigma_x \odot (y' + \mu_x)$) — Persamaan (2) | Bagian 3.1 | `model.py` $\rightarrow$ `NonStationaryTransformer.forward()` | Mengembalikan output ternormalisasi `y_norm` ke skala window input `y_hat = y_norm * std_x + mean_x`. |
| **Projector** untuk $\tau$ dan $\Delta$ — Persamaan (6) | Bagian 3.2 | `model.py` $\rightarrow$ `Projector` | MLP 2 lapis memprediksi $\log \tau$ (`tau = exp(log_tau)` dengan *clamp* `[-5.0, 5.0]`) dan `delta` dari data mentah `x` serta statistiknya (`std_x`, `mean_x`). |
| **De-stationary Attention** — Persamaan (5)–(6) | Bagian 3.2 | `model.py` $\rightarrow$ `DeStationaryAttention` | Menskalakan skor `Q @ K^T` dengan `tau` dan menambahkan `delta` sebelum pembagian $\sqrt{d_k}$ dan `softmax`. |
| **Encoder–Decoder & Embedding** | Bagian 3.2, Bagian 4 | `model.py` $\rightarrow$ `EncoderBlock`, `DecoderBlock`, `NonStationaryTransformer` | Menggabungkan *encoder* dan *decoder* berbasis `DeStationaryAttention` beserta *linear projection* ke `n_vars`. |

---

## 3. Pemetaan Pelatihan, Evaluasi, & Eksperimen Tambahan (Bagian 4 & Tabel 2)

| Komponen Eksperimen | Detail di Paper | Implementasi di Kode |
| :--- | :--- | :--- |
| *Loss function* & *optimizer* | L2 loss (MSE), Adam, *initial lr* `1e-4`, *batch size* `32` | `train.py` & `experiments.py` $\rightarrow$ `nn.MSELoss()`, `torch.optim.Adam(..., lr=1e-4)`, `batch_size=32` |
| Metrik evaluasi & *checkpoint* | MSE dan MAE (lebih kecil lebih baik) | `train.py` & `experiments.py` $\rightarrow$ `evaluate()`, menyimpan bobot dengan `val_mse` terendah |
| Reproduksi utama (`repro_base_96`) | Target Exchange ($S=96, O=96$): MSE `0.111`, MAE `0.237` | Hasil run (`seed=42`, `epochs=15`): Test MSE `0.1485`, Test MAE `0.2866` |
| Eksperimen tambahan (`experiments.py`) | Variasi *hyperparameter* / horizon (`proj_hidden`, `lr`, `pred_len`) | Tersimpan otomatis ke `experiment_results.csv`: `exp1_proj256_96` (MSE `0.1392`, MAE `0.2773`), `exp2_lr5e4_96` (MSE `0.1522`, MAE `0.2787`), `exp3_pred192` (MSE `0.2309`, MAE `0.3586`) |