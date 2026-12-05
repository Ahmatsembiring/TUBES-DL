# TUBES-DL — Reproduksi Paper SetFit

Repositori Tugas Besar Deep Learning untuk studi dan reproduksi metode **SetFit (Sentence Transformer Fine-Tuning)**.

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

> Nilai skor pada tabel di atas menggunakan skala persentase (0–100) sesuai penyajian pada Tabel 2 paper.
