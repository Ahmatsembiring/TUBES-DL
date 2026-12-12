# TUBES-DL — Reproduksi Paper SetFit

Repositori Tugas Besar Deep Learning untuk studi dan reproduksi metode **SetFit (Sentence Transformer Fine-Tuning)**.

---

## Identitas Kelompok

**Mata Kuliah:** Pembelajaran Mendalam (IF25-40401) · Teknik Informatika · Institut Teknologi Sumatera
**Nama Kelompok:** Kota Gajah · **Kelas:** RB

| No | Nama | NIM | Kontribusi |
| :-: | :--- | :-: | :--- |
| 1 | Muhammad Fatahillah Farid | 123140203 | `<diisi>` |
| 2 | Muhammad Fadhel | 123140106 | `<diisi>` |
| 3 | Ahmat Prayoga Sembiring | 123140053 | `<diisi>` |
| 4 | Tengku Hafid Diraputra | 123140043 | `<diisi>` |

---

## Status Proyek

- [x] Pipeline dua tahap SetFit berjalan di dataset CR ($N = 8$)
- [x] Reproduksi 10 split acak di CR ($N = 8$)
- [x] Reproduksi 6 dataset uji untuk $N = 8$ dan $N = 64$ (11 dari 12 sel ≥ 95% angka paper; SST-5 $N = 8$ = 93,5%, "Mendekati")
- [x] Eksperimen tambahan (E1 sampai E3, lihat bagian *Eksperimen Tambahan*)
- [x] `PAPER_TO_CODE.md` (diperbarui 12 Des 2026)
- [ ] Laporan IEEE dan slide (perlu memasukkan hasil E3)
- [ ] Video penjelasan (YouTube)
- [ ] Tag `v1.0`

---

## Informasi Paper

| Keterangan | Detail |
| :--- | :--- |
| **Judul Paper** | *Efficient Few-Shot Learning Without Prompts* (SetFit) |
| **Penulis** | Lewis Tunstall, Nils Reimers, Unso Eun Seo Jo, Luke Bates, Daniel Korat, Moshe Wasserblat, Oren Pereg |
| **Link Paper (arXiv)** | https://arxiv.org/abs/2209.11055 |
| **Link Kode GitHub Resmi** | https://github.com/huggingface/setfit |
| **Model Target** | `SetFit-MPNet` (`sentence-transformers/paraphrase-mpnet-base-v2`, 110M parameter) |
| **Organisasi Dataset (HF Hub)** | https://huggingface.co/SetFit |

---

## Ringkasan Metode

**SetFit** adalah kerangka kerja *few-shot text classification* yang efisien dan bebas *prompt* (*prompt-free*), tanpa memerlukan *verbalizer* ataupun model bahasa berukuran miliaran parameter. Pelatihan dilakukan dalam dua tahap:

1. **Contrastive Siamese Fine-Tuning**: Model *Sentence Transformer* (`paraphrase-mpnet-base-v2`) di-*fine-tune* secara kontrastif menggunakan pasangan kalimat positif (kelas sama) dan negatif (kelas berbeda) yang dibangkitkan dari data berlabel terbatas ($R = 20$ pasangan positif & negatif per kelas, *cosine-similarity loss*, learning rate $10^{-3}$, batch size 16, max sequence length 256, 1 epoch).
2. **Classification Head Training**: *Sentence Transformer* yang sudah di-*fine-tune* digunakan untuk mengekstraksi *sentence embeddings* dari data latih asli, lalu *classification head* (Logistic Regression) dilatih di atas *embeddings* tersebut.

Saat inferensi, teks baru dikodekan oleh *Sentence Transformer* hasil *fine-tuning*, lalu diklasifikasi oleh *classification head*.

Pemetaan detail dari bagian paper ke bagian kode ada di [`PAPER_TO_CODE.md`](PAPER_TO_CODE.md).

### Konfigurasi Eksperimen (mengikuti paper)

| Komponen | Nilai | Rujukan di Paper |
| :--- | :--- | :--- |
| Backbone | `paraphrase-mpnet-base-v2` (SetFit-MPNet) | Tabel 1, hlm. 4 |
| Pasangan per kelas ($R$) | 20 positif dan 20 negatif | Section 3.1, hlm. 3 |
| Loss | Cosine-similarity loss | Section 4.4, hlm. 4–5 |
| Learning rate | $10^{-3}$ di paper; **kami memakai $2 \times 10^{-5}$** (default kode resmi, lihat `PAPER_TO_CODE.md` §2 butir 2) | Section 4.4, hlm. 5 |
| Batch size | 16 | Section 4.4, hlm. 5 |
| Max sequence length | 256 token | Section 4.4, hlm. 5 |
| Epoch (tahap 1) | 1 | Section 4.4, hlm. 5 |
| Classification head | Logistic Regression | Section 3.1, hlm. 3 |
| Sampel latih per kelas ($N$) | 8 dan 64 | Section 5, hlm. 4–6 |
| Jumlah split acak | 10 per dataset dan per $N$ | Section 4.4, hlm. 4 |

---

## Dataset Uji (Test Datasets)

Berdasarkan **Tabel 6** pada paper (halaman 12), terdapat **6 dataset uji** yang semuanya tersedia di Hugging Face Hub organisasi [SetFit](https://huggingface.co/SetFit):

| No | Dataset | Jenis Tugas | Jumlah Kelas | Distribusi Label | Metrik | Tautan Hugging Face Hub |
| :-: | :--- | :--- | :-: | :--- | :--- | :--- |
| 1 | **SST-5** | Sentiment | 5 | Approx. equal | Accuracy | https://huggingface.co/datasets/SetFit/sst5 |
| 2 | **Amazon Counterfactual (EN)** | Counterfactual | 2 | 10% counterfactual | MCC | https://huggingface.co/datasets/SetFit/amazon_counterfactual_en |
| 3 | **CR (SentEval-CR)** | Sentiment | 2 | Equal | Accuracy | https://huggingface.co/datasets/SetFit/SentEval-CR |
| 4 | **Emotion** | Emotion | 6 | Equal | Accuracy | https://huggingface.co/datasets/SetFit/emotion |
| 5 | **Enron Spam** | Unwanted Language | 2 | Equal | Accuracy | https://huggingface.co/datasets/SetFit/enron_spam |
| 6 | **AG News** | Topic | 4 | Equal | Accuracy | https://huggingface.co/datasets/SetFit/ag_news |

---

## Metrik dan Angka Target dari Paper

* **Sumber**: Tabel 2, halaman 6 (*Section 5: Results*).
* **Model**: `SetFit-MPNet` (`paraphrase-mpnet-base-v2`).
* **Metrik Evaluasi**:
  * **Accuracy** untuk SST-5, CR, Emotion, Enron Spam, dan AG News.
  * **MCC (Matthews Correlation Coefficient)** untuk Amazon Counterfactual (EN).
* **Protokol Evaluasi**: Rata-rata dan standar deviasi dari **10 random training splits** untuk jumlah sampel latih $N = 8$ dan $N = 64$ per kelas.
* **Catatan Rata-rata**: Dataset **AG News** dikecualikan dari perhitungan rata-rata (`Rata-rata tanpa AGNews`) pada paper agar perbandingannya adil dengan baseline T-FEW yang menyertakan AG News dalam data pelatihannya.

### Tabel Target Skor `SetFit-MPNet`

| Skenario | SST-5 (Acc) | AmazonCF (MCC) | CR (Acc) | Emotion (Acc) | EnronSpam (Acc) | AGNews (Acc) | Rata-rata (tanpa AGNews) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **$N = 8$ per kelas** | 43.6 (±3.0) | 40.3 (±11.8) | 88.5 (±1.9) | 48.8 (±4.5) | 90.1 (±3.4) | 82.9 (±2.8) | **62.3** (±4.9) |
| **$N = 64$ per kelas** | 51.9 (±0.6) | 61.9 (±2.9) | 90.4 (±0.6) | 76.2 (±1.3) | 96.1 (±0.8) | 88.0 (±0.7) | **75.3** (±1.3) |

> Nilai skor pada tabel di atas menggunakan skala persentase (0–100) sesuai penyajian pada Tabel 2 paper. Untuk Amazon Counterfactual, nilai MCC pada evaluasi kami juga diskalakan ke 0–100 agar sebanding.

### Ambang Kinerja (95% dari Angka Paper)

Capaian dihitung sebagai **hasil ÷ angka paper**. Capaian ≥ 95% berarti tercapai; 90% sampai < 95% berarti mendekati; < 90% berarti belum mencapai ambang.

| Skenario | SST-5 | AmazonCF | CR | Emotion | EnronSpam | AGNews | Rata-rata (tanpa AGNews) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **$N = 8$ per kelas** | 41.4 | 38.3 | 84.1 | 46.4 | 85.6 | 78.8 | **59.2** |
| **$N = 64$ per kelas** | 49.3 | 58.8 | 85.9 | 72.4 | 91.3 | 83.6 | **71.5** |

---

## Hasil Reproduksi

Rata-rata (±std) dari 10 split acak (seed 0–9), skala 0–100, GPU T4 di Colab. Data mentah per split: `results/baseline.jsonl`; ringkasan: `results/baseline_summary.md` (dihasilkan `scripts/aggregate_results.py`).

### Hasil Kami

| Skenario | SST-5 (Acc) | AmazonCF (MCC) | CR (Acc) | Emotion (Acc) | EnronSpam (Acc) | AGNews (Acc) | Rata-rata (tanpa AGNews) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **$N = 8$ per kelas** | 40.8 (±2.8) | 53.1 (±10.1) | 88.3 (±2.9) | 50.0 (±6.3) | 88.1 (±5.0) | 82.7 (±1.6) | **64.1** |
| **$N = 64$ per kelas** | 52.9 (±0.8) | 62.6 (±4.1) | 90.7 (±1.0) | 76.5 (±1.6) | 96.7 (±1.0) | 87.9 (±0.6) | **75.9** |

### Capaian terhadap Angka Paper

Capaian = hasil ÷ angka paper. Tercapai ≥ 95%; Mendekati 90% sampai < 95%.

| Skenario | SST-5 | AmazonCF | CR | Emotion | EnronSpam | AGNews | Rata-rata (tanpa AGNews) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **$N = 8$ per kelas** | 93.5% (Mendekati) | 131.9% | 99.8% | 102.5% | 97.8% | 99.7% | 102.8% |
| **$N = 64$ per kelas** | 101.9% | 101.1% | 100.4% | 100.4% | 100.6% | 99.9% | 100.8% |

Ringkasan: 11 dari 12 sel Tercapai, rata-rata tanpa AGNews di atas paper pada kedua skenario. Satu sel di bawah ambang adalah SST-5 $N = 8$.

### Analisis Selisih

1. **SST-5 $N = 8$ (40,8 vs 43,6; 93,5%).** Penyebab terkuat adalah variansi split, bukan hyperparameter:
   * R = 40 (40,8 ± 3,3) dan lr = 1e-5 (40,5 ± 2,4) tidak memperbaiki hasil (`results/sst5_R40.jsonl`, `sst5_lr1e5.jsonl`).
   * Dengan 30 split (seed 0–29), rata-rata naik menjadi **41,9 ± 3,2 (96,0%)**, di atas ambang 41,42. Seed 0–9 rata-rata 40,8 sedangkan seed 10–29 ≈ 42,4 (`results/sst5_30split.jsonl`).
   * Kehati-hatian: galat baku rata-rata 30 split ≈ 0,6, jadi margin terhadap ambang tipis. Hasil utama tetap mengikuti protokol paper (10 split, 93,5%). Eksperimen 30 split dijalankan setelah hasil 10 split di bawah ambang, dan kami laporkan apa adanya.
2. **Amazon Counterfactual $N = 8$ jauh di atas paper (53,1 vs 40,3).** Std kami 10,1 dan std paper 11,8, jadi selisih sekitar satu std. Dugaan (belum diuji): split acak berbeda dan MCC sangat sensitif pada kelas minoritas. Kami tidak mengklaim modelnya lebih baik dari paper.
3. **Split tidak identik dengan paper.** Paper tidak merilis indeks 10 split-nya; kami memakai seed 0–9 dengan implementasi sendiri (tanpa pustaka `setfit`), sehingga selisih kecil wajar.
4. **Ketidakcocokan paper vs kode resmi.** Jumlah pasangan (`per_class` vs `per_sample`) dan learning rate (1e-3 vs 2e-5) dibahas di `PAPER_TO_CODE.md` §2. Baseline kami mengikuti kode resmi (`per_sample`, 2e-5). **Keterbatasan: varian `per_class` dan `lr = 1e-3` belum dijalankan**, jadi dampaknya belum diukur. Ini dicatat sebagai gap, bukan disimpulkan.

---

## Eksperimen Tambahan

Semua pada $N = 8$, 10 split, dibandingkan dengan baseline (SST-5 40,8 ± 2,8; CR 88,3 ± 2,9; Emotion 50,0 ± 6,3).

| No | Eksperimen | Hipotesis | Hasil | Data mentah |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Hyperparameter body (SST-5)**: R = 40 dan lr = 1e-5 | Pasangan lebih banyak atau lr lebih kecil menstabilkan fine-tuning dan menutup selisih SST-5 | **Ditolak.** R = 40: 40,8 ± 3,3; lr = 1e-5: 40,5 ± 2,4. Tidak ada perbaikan; R = 40 sekitar 3.800 s per split di T4 | `sst5_R40.jsonl`, `sst5_lr1e5.jsonl` |
| 2 | **Backbone RoBERTa** (`all-roberta-large-v1`, 355M; SST-5, CR, Emotion) | Backbone lebih besar memberi representasi lebih baik | **Ditolak.** Lebih buruk di ketiganya: SST-5 38,3 ± 3,5; CR 80,8 ± 6,3; Emotion 45,2 ± 4,3, dan sekitar 2,4× lebih lambat | `e_roberta.jsonl` |
| 3 | **Regularisasi head LR**: `C` = 0,1 dan 10 (default 1,0) | Head Logistic Regression overfit pada 16–48 embedding, jadi `C` kecil membantu | **Ditolak.** SST-5: 40,8 ± 2,7 (C=0,1) dan 40,6 ± 2,9 (C=10); CR: 88,3 ± 2,9 untuk keduanya; Emotion: 50,0 ± 6,2 dan 49,9 ± 6,3. Praktis sama dengan baseline, hasil tidak sensitif terhadap `C` | `e_head_C0.1.jsonl`, `e_head_C10.jsonl` |
| + | **Analisis 30 split (SST-5)** | Selisih terhadap paper berasal dari variansi split | **Didukung sebagian.** 41,9 ± 3,2 (96,0%), lihat Analisis Selisih | `sst5_30split.jsonl` |

Tafsiran E2: keunggulan RoBERTa di paper berasal dari benchmark RAFT (tugas dan jumlah data berbeda), jadi hasil ini tidak membantahnya. Penyebab di konfigurasi kami belum diketahui (kandidat: tanpa normalisasi embedding, overfit pada 16 sampel, jenis pretraining).

Notebook: `notebooks/02_sst5_experiments.ipynb` (E1, 30 split), `03_roberta_backbone.ipynb` (E2), `05_head_regularization.ipynb` (E3).

---

## Struktur Repositori

```
.
├── README.md
├── PAPER_TO_CODE.md        # peta bagian paper → bagian kode
├── requirements.txt
├── docs/                   # catatan progres (arsip coaching clinic)
├── notebooks/              # pembungkus tipis untuk Colab/Kaggle (tanpa logika baru)
├── src/setfit_repro/
│   ├── data.py             # pemuatan dataset dan sampling few-shot
│   ├── pairs.py            # pembuatan pasangan kalimat positif/negatif
│   ├── encoder.py          # Sentence Transformer (Transformer + mean pooling)
│   ├── trainer.py          # fine-tuning kontrastif + head Logistic Regression
│   ├── metrics.py          # metrik (Accuracy, MCC)
│   ├── targets.py          # angka target Tabel 2 dan ambang 95%/90%
│   └── debug_encoder.py    # encoder hashing untuk tes tanpa internet/GPU
├── scripts/
│   ├── run_experiment.py   # menjalankan eksperimen dari command line
│   └── aggregate_results.py# rekap .jsonl -> tabel mean±std vs paper
├── tests/test_core.py      # tes unit logika inti
└── results/                # data mentah per split (.jsonl) dan ringkasan
```

Laporan IEEE dan slide dikumpulkan terpisah (PDF); tautan di bagian *Tautan*.

---

## Cara Menjalankan

Komputasi dilakukan di Google Colab / Kaggle dengan GPU.

```bash
# 1. Clone repositori
git clone https://github.com/fathfarid144-cmd/TUBES-DL.git
cd TUBES-DL

# 2. Pasang dependensi dan jalankan tes
pip install -r requirements.txt
python -m pytest -q tests

# 3. Jalankan satu eksperimen (contoh: CR, 8 sampel per kelas, 10 split)
python scripts/run_experiment.py --datasets cr --n-shots 8 --seeds 0-9 --amp --tag baseline

# 4. Rekap hasil vs angka paper
python scripts/aggregate_results.py results/baseline.jsonl --out results/baseline_summary.md
```

Hasil disimpan di `results/<tag>.jsonl` (satu baris = satu seed) dan bisa dilanjutkan jika sesi terputus. Opsi lain: `--datasets all`, `--n-shots 8 64`, `--model mpnet|roberta|minilm`, `--R`, `--pair-mode per_sample|per_class`, `--lr`, `--head-C`, `--l2-normalize`.

Eksperimen E3 (regularisasi head), contoh:

```bash
python scripts/run_experiment.py --datasets sst5 emotion cr --n-shots 8 --seeds 0-9 --amp --head-C 0.1 --tag e_head_C0.1
```

> Catatan: notebook berisi pembungkus yang memanggil skrip di atas; semua logika ada di `src/setfit_repro/`. Perintah di atas belum diuji ulang dari clone bersih pada sesi ini.

---

## Tautan

* Paper: https://arxiv.org/abs/2209.11055
* Kode resmi SetFit: https://github.com/huggingface/setfit
* Dataset: https://huggingface.co/SetFit
* Video penjelasan (YouTube): `<tautan>`
* Laporan: `<tautan / path di folder report/>`

## Referensi

Tunstall, L., Reimers, N., Jo, U. E. S., Bates, L., Korat, D., Wasserblat, M., & Pereg, O. (2022). *Efficient Few-Shot Learning Without Prompts*. arXiv:2209.11055.

## Catatan

Proyek ini adalah tugas perkuliahan. Seluruh anggota kelompok wajib dapat menjelaskan kode di repositori ini.
