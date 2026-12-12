# Eksperimen Hyperparameter SetFit + MPNet (SST-5 Full Dataset)

Folder [eksperimen/](eksperimen/) berisi baseline serta serangkaian eksperimen tuning hyperparameter berbasis **SetFit** (`sentence-transformers/all-mpnet-base-v2`) pada dataset **SST-5** skala penuh (`8.544` train, `1.101` validation, `2.210` test). Setiap eksperimen mengubah **satu hyperparameter spesifik** dari baseline untuk mengukur pengaruhnya terhadap performa klasifikasi dan efisiensi waktu pelatihan.

---

## Struktur Folder

```text
eksperimen/
├── setfit-sst5 (1).ipynb                 # Baseline (iter=20, lr=2e-5, bs=16, oversampling)
├── exp1_num_iterations_5.ipynb           # Exp 1: NUM_ITERATIONS = 5
├── exp2_body_lr_1e5.ipynb                # Exp 2: BODY_LEARNING_RATE = 1e-5
├── exp3_batch_size_32.ipynb              # Exp 3: BODY_BATCH_SIZE & HEAD_BATCH_SIZE = 32
└── Hasil Running/
    ├── Hasil Baseline/                   # CSV evaluasi, report, confusion matrix, test predictions
    ├── Hasil eksperimen iteration/       # CSV hasil Exp 1 (NUM_ITERATIONS = 5)
    ├── Hasil eksperimen learning rate/   # CSV hasil Exp 2 (BODY_LEARNING_RATE = 1e-5)
    └── Hasil eksperimen batch size/      # CSV hasil Exp 3 (BATCH_SIZE = 32)
```

---

## Daftar Konfigurasi Eksperimen

| Notebook | Parameter Diubah | Baseline | Nilai Baru | Status |
|---|---|---:|---:|---|
| `setfit-sst5 (1).ipynb` | *(Baseline)* | `iter=20`, `lr=2e-5`, `bs=16` | - | Selesai |
| `exp1_num_iterations_5.ipynb` | `NUM_ITERATIONS` | `20` | `5` | Selesai |
| `exp2_body_lr_1e5.ipynb` | `BODY_LEARNING_RATE` | `2e-5` | `1e-5` | Selesai |
| `exp3_batch_size_32.ipynb` | `BODY_BATCH_SIZE` & `HEAD_BATCH_SIZE` | `16` | `32` | Selesai |

---

## Hasil Evaluasi (Data Test SST-5, n = 2.210)

> Semua angka diambil langsung dari file `evaluation_results.csv` di dalam folder `Hasil Running/`.

| Eksperimen | Accuracy | Precision Macro | Recall Macro | F1 Macro | F1 Weighted | Waktu Training (Menit) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline** (`iter=20`, `lr=2e-5`, `bs=16`) | 0.5661 (56.61%) | 0.5641 | 0.5541 | 0.5580 | 0.5677 | 87.85 |
| **Exp 1** (`NUM_ITERATIONS = 5`) | 0.5633 (56.33%) | **0.5782** | 0.5426 | 0.5508 | 0.5643 | **22.25** (~4.0x lebih cepat) |
| **Exp 2** (`BODY_LEARNING_RATE = 1e-5`) | 0.5529 (55.29%) | 0.5551 | 0.5410 | 0.5461 | 0.5550 | 84.14 |
| **Exp 3** (`BATCH_SIZE = 32`) | **0.5692** (56.92%) | 0.5655 | **0.5560** | **0.5597** | **0.5699** | 105.50 |

---

## Perbandingan F1-Score per Kelas

| Kelas Sentimen | Support | Baseline | Exp 1 (`iter=5`) | Exp 2 (`lr=1e-5`) | Exp 3 (`bs=32`) |
|---|---:|---:|---:|---:|---:|
| `very negative` | 279 | **0.5115** | 0.4874 | 0.5097 | 0.5029 |
| `negative` | 633 | 0.5954 | **0.6154** | 0.5818 | 0.6029 |
| `neutral` | 389 | 0.4150 | **0.4553** | 0.3962 | 0.4337 |
| `positive` | 510 | **0.6078** | 0.6057 | 0.5955 | 0.6000 |
| `very positive` | 399 | **0.6606** | 0.5905 | 0.6472 | 0.6589 |

---

## Perbandingan dengan Paper SetFit (Tunstall et al., 2022)

Referensi: *Efficient Few-Shot Learning Without Prompts* (arXiv:2209.11055), Tabel 2 (dataset SST-5, metrik Accuracy).

| Sumber / Metode | Backbone | Data Latih | Accuracy SST-5 |
|---|---|---|---:|
| Paper — SetFit (Few-Shot `N = 8`) | `paraphrase-mpnet-base-v2` (110M) | 40 sampel | 43.60% |
| Paper — SetFit (Few-Shot `N = 64`) | `paraphrase-mpnet-base-v2` (110M) | 320 sampel | 51.90% |
| **Baseline** (`setfit-sst5 (1).ipynb`) | `all-mpnet-base-v2` (110M) | Full (8.544 sampel) | **56.61%** |
| **Exp 1** (`NUM_ITERATIONS = 5`) | `all-mpnet-base-v2` (110M) | Full (8.544 sampel) | **56.33%** |
| **Exp 2** (`BODY_LEARNING_RATE = 1e-5`) | `all-mpnet-base-v2` (110M) | Full (8.544 sampel) | **55.29%** |
| **Exp 3** (`BATCH_SIZE = 32`) | `all-mpnet-base-v2` (110M) | Full (8.544 sampel) | **56.92%** |
| Paper — Upper Bound (Full Fine-Tuning) | `RoBERTa-large` (355M) | Full (8.544 sampel) | 59.80% |

---

## Ringkasan Analisis

1. **Trade-off Efisiensi vs Akurasi pada Exp 1 (`NUM_ITERATIONS = 5`):**  
   Menurunkan `NUM_ITERATIONS` dari `20` menjadi `5` memangkas waktu pelatihan sebesar **74,7%** (dari **87,85 menit** menjadi **22,25 menit** di GPU Tesla T4), dengan penurunan Accuracy yang sangat kecil (**-0,27%**, dari `56.61%` ke `56.33%`). Bahkan **Precision Macro naik +1,41%** dan F1 kelas tersulit (`neutral`) meningkat signifikan dari **`0.4150` menjadi `0.4553` (+4,02%)**, meski recall pada kelas ekstrem (`very positive` & `very negative`) menurun.
2. **Penurunan Performa pada Exp 2 (`BODY_LEARNING_RATE = 1e-5`):**  
   Menurunkan learning rate body dari `2e-5` ke `1e-5` (pada `BODY_EPOCHS = 1`) menurunkan performa secara konsisten di seluruh 5 kelas (**Accuracy turun -1,31%** menjadi `55.29%`, **F1 Macro turun -1,20%** menjadi `0.5461`) tanpa penghematan waktu yang berarti (`84,14 menit`). Hal ini mengindikasikan model mengalami *under-convergence* dengan learning rate terlalu kecil dalam 1 epoch.
3. **Performa Tertinggi pada Exp 3 (`BATCH_SIZE = 32`):**  
   Menaikkan `BODY_BATCH_SIZE` dan `HEAD_BATCH_SIZE` dari `16` ke `32` menghasilkan performa tertinggi di antara seluruh konfigurasi (**Accuracy `56.92%`**, **Recall Macro `0.5560`**, **F1 Macro `0.5597`**, dan **F1 Weighted `0.5699`**), dengan peningkatan F1 dibanding baseline terutama pada kelas `negative` (`0.5954` → `0.6029`) dan `neutral` (`0.4150` → `0.4337`). Namun, waktu pelatihan meningkat menjadi **105,50 menit** (lebih lama ~20,1% dibanding baseline `87,85 menit`).
4. **Posisi terhadap Paper:**  
   Dengan model `all-mpnet-base-v2` (110M parameter, ~3x lebih kecil dari `RoBERTa-large`), pendekatan SetFit pada full dataset SST-5 mampu mencapai **~92–95% dari batas atas (*upper bound*) RoBERTa-large di paper (`59.80%`)**, dengan capaian tertinggi **95,18%** pada Exp 3 (`56.92%`).

---

## Cara Menjalankan Notebook
1. Upload file `.ipynb` ke **Kaggle** (aktifkan **GPU T4 x2**, **Internet ON**, dan **Persistence: Files only**).
2. Jalankan **Run All**.
3. Setelah Cell 15 selesai, unduh 4 file CSV (`evaluation_results.csv`, `classification_report.csv`, `test_predictions.csv`, `confusion_matrix.csv`) dari panel **Output** (`/kaggle/working/...`).
