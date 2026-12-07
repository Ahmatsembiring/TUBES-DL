# PAPER_TO_CODE.md — Peta paper ke kode

Paper: *Efficient Few-Shot Learning Without Prompts* (SetFit), Tunstall et al., 2022 — arXiv:2209.11055
Kode rujukan: https://github.com/huggingface/setfit (hanya dibaca untuk verifikasi detail; implementasi di repo ini ditulis sendiri, tidak memanggil library `setfit`).

## 1. Peta bagian paper → kode

| Bagian paper | Isi | File / fungsi |
|---|---|---|
| Sec 3.1 — *ST fine-tuning*: triplet positif/negatif `(x_i, x_j, 1/0)`, `R=20` | Pembentukan pasangan kontrastif | `src/setfit_repro/pairs.py::generate_pairs` |
| Sec 3.1 — fine-tuning Siamese, cosine-similarity loss (Sec 4.4) | Loop training: `MSE(cos(u,v), label)`, AdamW, warmup 10% + decay linear | `trainer.py::SetFitClassifier.finetune_encoder` |
| Sec 3 — Sentence Transformer (body + pooling) | Transformer + mean pooling | `encoder.py::HFSentenceEncoder` |
| Sec 3.1 — *Classification head training*: `Emb = ST(x)`, Logistic Regression | Encode data latih, fit LR | `trainer.py::SetFitClassifier.train_head` |
| Sec 3.1 — *Inference*: `x_pred = CH(ST(x))` | Prediksi | `trainer.py::SetFitClassifier.predict` |
| Sec 4.1 / Tabel 6 — 6 dataset test | Registri dataset HF `SetFit/*` | `data.py::DATASETS`, `load_dataset_splits` |
| Sec 4.4 — 10 split acak per dataset & N | Sampling N contoh per kelas, seed 0–9 | `data.py::sample_few_shot`, `scripts/run_experiment.py --seeds 0-9` |
| Sec 4.4 — batch 16, max_len 256, 1 epoch | Hyperparameter default | `trainer.py::SetFitConfig`, `encoder.py` |
| Tabel 6 — metrik (Accuracy; MCC untuk Amazon CF) | Metrik | `metrics.py::compute_score` |
| Tabel 1 — varian model (MPNet 110M, RoBERTa 355M, MiniLM 15M) | Pilihan backbone | `scripts/run_experiment.py::MODELS` |
| Tabel 2 — angka target N=8, N=64 | Target reproduksi + ambang 95%/90% | `targets.py`, `scripts/aggregate_results.py` |

## 2. Catatan ketidakcocokan paper vs kode resmi (bahan analisis selisih)

1. **Jumlah pasangan.** Teks paper (Sec 3.1) menulis `|T| = 2·R·|C|` (R pasangan positif + R negatif *per kelas*). Kode resmi (`num_iterations=20`) membentuk 1 pasangan positif + 1 negatif *per sampel* per iterasi, yaitu `2·R·|D|`. Untuk CR N=8 (|D|=16): rumus paper = 80 pasangan (5 langkah), kode resmi = 640 pasangan (40 langkah). Kedua mode tersedia: `--pair-mode per_sample` (default, perilaku kode resmi) dan `--pair-mode per_class` (rumus paper harfiah). Perlu dijalankan keduanya dan dilaporkan.
2. **Learning rate.** Sec 4.4 menulis `1e-3`. Default kode resmi untuk body adalah `2e-5` (head LR `1e-2` hanya untuk head PyTorch, bukan LR sklearn). `1e-3` untuk fine-tuning seluruh transformer berpotensi merusak bobot pretrained. Default repo: `2e-5`; `--lr 1e-3` tersedia sebagai uji literal paper.
3. **Split data.** Paper memakai 10 split acak tetapi tidak merilis daftar indeksnya di paper; split kita (seed 0–9) tidak identik, jadi selisih kecil wajar (std di Tabel 2 cukup besar: Amazon CF N=8 ±11,8; Emotion N=64 ±1,3).
4. **Pasangan positif.** Kode ini menghindari memasangkan sampel dengan dirinya sendiri bila kelas punya >1 contoh (kode resmi tidak melarang). Dampak diperkirakan kecil.
5. **Rata-rata** paper mengeluarkan AG News (ada di training set T-Few). Skrip agregasi mengikuti itu.

## 3. Ambang kinerja (Tabel 1 panduan: Tercapai ≥95%, Mendekati 90–<95%)

**N = 8 per kelas**

| Dataset | Paper | Ambang Mendekati (90%) | Ambang Tercapai (95%) |
|---|---|---|---|
| SST-5 | 43.6 | 39.24 | 41.42 |
| Amazon CF (MCC) | 40.3 | 36.27 | 38.28 |
| CR | 88.5 | 79.65 | 84.08 |
| Emotion | 48.8 | 43.92 | 46.36 |
| Enron Spam | 90.1 | 81.09 | 85.59 |
| AG News | 82.9 | 74.61 | 78.75 |
| Rata-rata (tanpa AGNews) | 62.3 | 56.07 | 59.18 |

**N = 64 per kelas**

| Dataset | Paper | Ambang Mendekati (90%) | Ambang Tercapai (95%) |
|---|---|---|---|
| SST-5 | 51.9 | 46.71 | 49.30 |
| Amazon CF (MCC) | 61.9 | 55.71 | 58.80 |
| CR | 90.4 | 81.36 | 85.88 |
| Emotion | 76.2 | 68.58 | 72.39 |
| Enron Spam | 96.1 | 86.49 | 91.29 |
| AG News | 88.0 | 79.20 | 83.60 |
| Rata-rata (tanpa AGNews) | 75.3 | 67.77 | 71.53 |



Capaian = hasil ÷ angka paper. Ambang diterapkan per dataset dan pada rata-rata.

## 4. Eksperimen tambahan (1–3, sesuai panduan)

Rencana (pilih 1–3, sesuaikan dengan hasil reproduksi):

| Kode | Eksperimen | Hipotesis | Cara jalan |
|---|---|---|---|
| E1 | `per_class` vs `per_sample` (ablasi jumlah pasangan) | Pasangan lebih banyak → lebih stabil, terutama N=8 | `--pair-mode per_class --tag e1_per_class` |
| E2 | Sensitivitas R ∈ {5, 10, 20, 40} | Gain jenuh setelah R tertentu; biaya latih naik linear | `--R 10 --tag e2_R10` dst. |
| E3 | Learning rate {2e-5, 1e-4, 1e-3} | `1e-3` literal paper lebih buruk | `--lr 1e-3 --tag e3_lr1e-3` dst. |

Kandidat lain bila waktu ada: backbone `minilm` (efisiensi), loss alternatif (triplet/SupCon).
