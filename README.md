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

- [ ] Pipeline dua tahap SetFit berjalan di dataset CR ($N = 8$)
- [ ] Reproduksi 10 split acak di CR ($N = 8$)
- [ ] Reproduksi 6 dataset uji untuk $N = 8$ dan $N = 64$
- [ ] Eksperimen tambahan (1–3)
- [ ] `PAPER_TO_CODE.md` lengkap
- [ ] Laporan IEEE dan slide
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
| Learning rate | $10^{-3}$ | Section 4.4, hlm. 5 |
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

> Diisi setelah eksperimen selesai: rata-rata (±std) dari 10 split acak, skala 0–100.

### Hasil Kami

| Skenario | SST-5 (Acc) | AmazonCF (MCC) | CR (Acc) | Emotion (Acc) | EnronSpam (Acc) | AGNews (Acc) | Rata-rata (tanpa AGNews) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **$N = 8$ per kelas** | – | – | – | – | – | – | – |
| **$N = 64$ per kelas** | – | – | – | – | – | – | – |

### Capaian terhadap Angka Paper

| Skenario | SST-5 | AmazonCF | CR | Emotion | EnronSpam | AGNews | Rata-rata (tanpa AGNews) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **$N = 8$ per kelas** | – | – | – | – | – | – | – |
| **$N = 64$ per kelas** | – | – | – | – | – | – | – |

### Analisis Selisih

`<Diisi setelah hasil keluar: jelaskan selisih terhadap paper beserta buktinya, misalnya perbedaan versi library, seed, pembagian data, atau detail implementasi.>`

---

## Eksperimen Tambahan

| No | Eksperimen | Hipotesis | Hasil |
| :-: | :--- | :--- | :--- |
| 1 | `<diisi>` | `<diisi>` | – |
| 2 | `<diisi>` | `<diisi>` | – |
| 3 | `<diisi>` | `<diisi>` | – |

---

## Struktur Repositori

```
.
├── README.md
├── PAPER_TO_CODE.md        # peta bagian paper → bagian kode
├── requirements.txt
├── notebooks/              # notebook eksplorasi dan eksperimen
├── src/
│   ├── data.py             # pemuatan dataset dan sampling few-shot
│   ├── pairs.py            # pembuatan pasangan kalimat positif/negatif
│   ├── train.py            # fine-tuning Sentence Transformer + Logistic Regression
│   ├── evaluate.py         # metrik (Accuracy, MCC)
│   └── run_experiment.py   # menjalankan eksperimen dari command line
├── results/                # tabel dan log hasil eksperimen
└── report/                 # laporan IEEE (PDF) dan slide
```

> Sesuaikan struktur ini dengan isi repositori yang sebenarnya.

---

## Cara Menjalankan

Komputasi dilakukan di Google Colab / Kaggle dengan GPU.

```bash
# 1. Clone repositori
git clone https://github.com/<USERNAME>/<NAMA-REPO>.git
cd <NAMA-REPO>

# 2. Pasang dependensi
pip install -r requirements.txt

# 3. Jalankan satu eksperimen (contoh: CR, 8 sampel per kelas, 10 split)
python src/run_experiment.py --dataset cr --n_shot 8 --n_splits 10
```

Hasil disimpan di folder `results/`.

> Perintah dan argumen di atas harus disesuaikan dengan skrip yang sebenarnya, lalu diuji dari hasil clone yang bersih.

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
