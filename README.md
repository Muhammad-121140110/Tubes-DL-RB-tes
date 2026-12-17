# Reimplementasi dan Eksperimen Lanjutan Non-stationary Transformers

Implementasi ulang **Non-stationary Transformers** (*Liu et al., NeurIPS 2022*) menggunakan PyTorch untuk *multivariate time series forecasting* pada dataset **Exchange** (`exchange_rate.txt.gz`), mencakup reproduksi *baseline* (`seq_len=96`, `pred_len=96`), tiga eksperimen lanjutan, pembuatan visualisasi evaluasi, dan pemetaan *paper-to-code*.

---

## Ringkasan Makalah & Latar Belakang

Deret waktu dunia nyata kerap bersifat non-stasioner, yakni mengalami perubahan distribusi statistik (rata-rata dan varians) seiring berjalannya waktu. Normalisasi per-*window* membantu menstabilkan distribusi input, tetapi berisiko menimbulkan *over-stationarization* ketika pola fluktuasi khas deret asli ikut teredam dan bobot *attention* menjadi terlalu seragam.

Makalah **Non-stationary Transformers** (*Liu et al., NeurIPS 2022*) mengatasi dilema tersebut melalui dua mekanisme utama:
- **Series Stationarization:** menormalisasi tiap *window* input $x \in \mathbb{R}^{S \times C}$ menggunakan rata-rata ($\mu_x$) dan simpangan baku ($\sigma_x$) sepanjang dimensi waktu, lalu mengembalikan keluaran prediksi ke skala *window* melalui *de-normalization* setelah diproses *encoder–decoder*.
- **Projector & De-stationary Attention:** menggunakan MLP 2 lapis (aktivasi GELU) untuk memprediksi faktor penskalaan positif ($\tau$) dan vektor pergeseran ($\Delta$) dari data mentah beserta statistiknya, lalu menerapkan $\tau$ dan $\Delta$ pada skor *attention* sebelum *softmax* agar dinamika non-stasioner tetap terjaga.

---

## Sumber Makalah, Kode Resmi & Dataset

- **Makalah Asli:** *Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting* — Yong Liu, Haixu Wu, Jianmin Wang, dan Mingsheng Long (*NeurIPS 2022*, `arXiv:2205.14415`, https://arxiv.org/abs/2205.14415).
- **Repositori Resmi Makalah:** `thuml/Nonstationary_Transformers` (https://github.com/thuml/Nonstationary_Transformers).
- **Dataset:** **Exchange** (`exchange_rate.txt.gz`, dari *Multivariate Time Series Data* oleh Guokun Lai dkk., https://github.com/laiguokun/multivariate-time-series-data). Berisi **8 variabel** nilai tukar mata uang harian dengan **7.588 observasi** berurutan (pada makalah aslinya juga diuji pada *benchmark* lain seperti ETT, Weather, ECL, Traffic, dan ILI).

---

## Struktur Repositori

- `data.py` — pemuatan dataset Exchange, *chronological split* `7:1:2` (`train` 70%, `val` 10%, `test` 20%) tanpa pengacakan antar-waktu, *fitting* `StandardScaler` khusus pada data *train* untuk mencegah *data leakage*, dan penyusunan *sliding window* (`seq_len`, `pred_len`).
- `model.py` — definisi `DeStationaryAttention`, `Projector`, `EncoderBlock`, `DecoderBlock`, dan `NonStationaryTransformer`.
- `train.py` — pelatihan *baseline* (`seed=42`, `epochs=15`), penyimpanan *checkpoint* terbaik (`checkpoints/best_model_seed42.pt`) berdasarkan *validation MSE* terendah, dan evaluasi *test set*.
- `experiments.py` — menjalankan seluruh konfigurasi eksperimen dan menyimpan ringkasan metrik ke `experiment_results.csv`.
- `plot_figures.py` — menghasilkan grafik `fig2_train_val_loss.png` dan `fig3_exp_comparison.png`.
- `PAPER_TO_CODE.md` — tabel pemetaan konsep, persamaan matematis, dan protokol eksperimen makalah ke modul kode.
- `experiment_results.csv` — rekap hasil evaluasi seluruh eksperimen.
- `fig2_train_val_loss.png` & `fig3_exp_comparison.png` — grafik kurva *training vs. validation MSE* per epoch dan perbandingan *test MSE/MAE* antar eksperimen.

---

## Instalasi & Persiapan Data

1. Pasang dependensi Python yang diperlukan:

```bash
pip install torch numpy pandas matplotlib scikit-learn
```

2. Letakkan file dataset Exchange pada direktori `data/exchange_rate.txt.gz` (8 variabel, 7.588 observasi harian).

---

## Cara Menjalankan

### 1. Pelatihan & Evaluasi Baseline (`seq_len=96`, `pred_len=96`)

```bash
python train.py --csv_path data/exchange_rate.txt.gz --epochs 15 --seed 42
```

### 2. Menjalankan Eksperimen Lanjutan

```bash
python experiments.py
```

### 3. Membuat Grafik Hasil Eksperimen

```bash
python plot_figures.py
```

---

## Rincian Eksperimen & Hasil (Dataset Exchange, `seed=42`, `15` Epoch)

Konfigurasi default pelatihan menggunakan *loss* MSE, *optimizer* Adam, *batch size* `32`, `d_model=128`, `n_heads=4`, `e_layers=2`, `d_layers=1`, `d_ff=256`, `proj_hidden=128`, dan `lr=1e-4`. Sebagai acuan, target makalah pada Exchange (`seq_len=96`, `pred_len=96`) adalah **MSE `0.111`** dan **MAE `0.237`**.

| Eksperimen | Apa yang Diuji / Diubah | `seq_len` | `pred_len` | `proj_hidden` | `lr` | Best Val MSE | Test MSE | Test MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `repro_base_96` (Baseline) | Reproduksi utama (`S=96, O=96`) | 96 | 96 | 128 | 1e-4 | 0.229090 | 0.148463 | 0.286631 |
| `exp1_proj256_96` | Kapasitas `Projector` (`128 -> 256`) | 96 | 96 | 256 | 1e-4 | 0.275011 | 0.139157 | 0.277259 |
| `exp2_lr5e4_96` | *Learning rate* (`1e-4 -> 5e-4`) | 96 | 96 | 128 | 5e-4 | 0.233861 | 0.152186 | 0.278743 |
| `exp3_pred192` | Horizon prediksi (`96 -> 192`) | 96 | 192 | 128 | 1e-4 | 0.222434 | 0.230870 | 0.358637 |

### Analisis Hasil

- **Reproduksi Baseline (`repro_base_96`):** *Best validation MSE* tercapai pada Epoch 01 (`0.2291`), sementara pada epoch-epoch berikutnya *train MSE* terus turun (`0.1701` hingga `0.0361`) namun *validation MSE* naik (`0.3263–0.5039`) akibat *overfitting* pada data latih. Evaluasi *checkpoint* terbaik menghasilkan *Test MSE* `0.1485` dan *Test MAE* `0.2866` (rasio terhadap target makalah `0.111/0.1485 = 74.75%` untuk MSE dan `0.237/0.2866 = 82.70%` untuk MAE).
- **Eksperimen 1 — Kapasitas Projector (`exp1_proj256_96`):** menaikkan `proj_hidden` dari `128` menjadi `256` menurunkan *Test MSE* menjadi `0.1392` (membaik `6.26%` dari *baseline*) dan *Test MAE* menjadi `0.2773` (membaik `3.25%`), menunjukkan kapasitas MLP yang lebih besar membantu memetakan $\tau$ dan $\Delta$ secara lebih ekspresif.
- **Eksperimen 2 — Learning Rate (`exp2_lr5e4_96`):** menaikkan `lr` menjadi `5e-4` memperbaiki *Test MAE* menjadi `0.2787` (vs `0.2866`), tetapi *Test MSE* sedikit lebih tinggi (`0.1522` vs `0.1485`).
- **Eksperimen 3 — Horizon Prediksi Panjang (`exp3_pred192`):** memperpanjang `pred_len` ke `192` menaikkan *Test MSE* menjadi `0.2309` dan *Test MAE* menjadi `0.3586` akibat akumulasi ketidakpastian pada prediksi jangka lebih panjang.

---

## Referensi

- Y. Liu, H. Wu, J. Wang, and M. Long, *"Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting,"* *Advances in Neural Information Processing Systems (NeurIPS)*, 2022 (`arXiv:2205.14415`).
- G. Lai, W.-C. Chang, Y. Yang, and H. Liu, *"Modeling Long- and Short-Term Temporal Patterns with Deep Neural Networks,"* *SIGIR*, 2018 (dataset *Exchange Rate*)
````[cite: 5, 8, 9, 12, 13, 14, 15, 16]


## Link Youtube Video Demo / Presentasi

- [Video Presentasi / Demo](https://www.youtube.com/watch?v=HOXaIyyDnts)
