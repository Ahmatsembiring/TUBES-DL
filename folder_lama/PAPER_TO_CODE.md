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

1. **Jumlah pasangan.** Teks paper (Sec 3.1) menulis `|T| = 2·R·|C|` (R pasangan positif + R negatif *per kelas*). Kode resmi (`num_iterations=20`) membentuk 1 pasangan positif + 1 negatif *per sampel* per iterasi, yaitu `2·R·|D|`. Untuk CR N=8 (|D|=16): rumus paper = 80 pasangan (5 langkah), kode resmi = 640 pasangan (40 langkah). Kedua mode tersedia: `--pair-mode per_sample` (default, perilaku kode resmi) dan `--pair-mode per_class` (rumus paper harfiah). **Status: baseline memakai `per_sample`; `per_class` BELUM dijalankan, dampaknya belum diukur (gap yang dilaporkan di laporan).** Hasil `per_sample` saja sudah mencapai ≥ 95% di 11 dari 12 sel.
2. **Learning rate.** Sec 4.4 menulis `1e-3`. Default kode resmi untuk body adalah `2e-5` (head LR `1e-2` hanya untuk head PyTorch, bukan LR sklearn). `1e-3` untuk fine-tuning seluruh transformer berpotensi merusak bobot pretrained. Default repo: `2e-5`; `--lr 1e-3` tersedia sebagai uji literal paper. **Status: `lr = 1e-3` pada implementasi kami BELUM dijalankan; hanya `lr = 1e-5` (SST-5) yang diuji (`results/sst5_lr1e5.jsonl`).** Klaim bahwa `1e-3` merusak bobot masih hipotesis, bukan temuan.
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

## 4. Eksperimen tambahan (yang benar-benar dijalankan)

Rencana awal (E1 `per_class`, E2 sensitivitas R, E3 sweep lr) diganti setelah baseline selesai, dengan fokus menjelaskan selisih SST-5 N=8. Semua N=8, 10 split.

| Kode | Eksperimen | Hasil | Opsi CLI | Data mentah | Notebook |
|---|---|---|---|---|---|
| E1 | SST-5: R=40 dan lr=1e-5 | Tidak ada perbaikan (40,8 ± 3,3; 40,5 ± 2,4 vs 40,8 ± 2,8) | `--R 40`, `--lr 1e-5` | `sst5_R40.jsonl`, `sst5_lr1e5.jsonl` | `02_sst5_experiments` |
| E1b | SST-5: 30 split | 41,9 ± 3,2 (96,0%) | `--seeds 0-29` | `sst5_30split.jsonl` | `02_sst5_experiments` |
| E2 | Backbone `all-roberta-large-v1` (SST-5, CR, Emotion) | Lebih buruk: 38,3 / 80,8 / 45,2 | `--model roberta` | `e_roberta.jsonl` | `03_roberta_backbone` |
| E3 | Regularisasi head LR, `C` = 0,1 dan 10 | Tidak ada perbaikan (selisih ≤ 0,2 poin) | `--head-C 0.1`, `--head-C 10` | `e_head_C0.1.jsonl`, `e_head_C10.jsonl` | `05_head_regularization` |

Peta kode untuk E3: `trainer.py::SetFitConfig.head_C` dan `l2_normalize` (dipakai di `train_head`), diteruskan dari `scripts/run_experiment.py --head-C / --l2-normalize`. `src/setfit_repro/debug_encoder.py` (encoder hashing) hanya untuk tes tanpa internet/GPU, bukan bagian eksperimen paper.

**Belum dijalankan (gap untuk laporan):** `--pair-mode per_class`, `--lr 1e-3`, `--l2-normalize`, sensitivitas R selain 20 dan 40, backbone `minilm`.
