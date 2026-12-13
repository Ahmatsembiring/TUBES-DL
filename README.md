# Klasifikasi sentimen SST-5 dengan SetFit dan MPNet

Proyek ini menguji pengaruh jumlah iterasi pembentukan pasangan, *learning rate* encoder, dan ukuran batch terhadap akurasi serta waktu pelatihan. Tim menggunakan library SetFit dengan `sentence-transformers/all-mpnet-base-v2` pada seluruh data latih [SST-5](https://huggingface.co/datasets/SetFit/sst5).

**Akurasi tertinggi** diperoleh dengan batch 32 (56,92%). **Pelatihan tercepat** menggunakan 5 iterasi (22,25 menit) dengan akurasi 56,33%.

[Ikuti pemetaan paper ke sel notebook](PAPER_TO_CODE.md) untuk melihat cara kerja model dan perbedaan dengan protokol *few-shot* pada paper. Dokumentasi ini membahas empat notebook di [eksperimen](eksperimen/). Direktori `folder_lama/` berisi arsip implementasi sebelumnya.

## Data dan rancangan eksperimen

SST-5 membagi ulasan film menjadi lima kelas sentimen, dari sangat negatif sampai sangat positif. Tim menggunakan 8.544 contoh latih, 1.101 contoh validasi, dan 2.210 contoh uji. Setiap notebook memulai pelatihan dari model pralatih yang sama dengan seed 42, satu epoch encoder, dan panjang maksimum 256 token.

| Notebook | Iterasi pasangan | Learning rate encoder | Batch encoder / head | Hasil |
|---|---:|---:|---:|---|
| [Baseline](eksperimen/setfit-sst5%20%281%29.ipynb) | 20 | 2e-5 | 16 / 16 | [CSV](eksperimen/Hasil%20Running/Hasil%20Baseline/) |
| [Exp 1](eksperimen/exp1_num_iterations_5.ipynb) | **5** | 2e-5 | 16 / 16 | [CSV](eksperimen/Hasil%20Running/Hasil%20eksperimen%20iteration/) |
| [Exp 2](eksperimen/exp2_body_lr_1e5.ipynb) | 20 | **1e-5** | 16 / 16 | [CSV](eksperimen/Hasil%20Running/Hasil%20eksperimen%20learning%20rate/) |
| [Exp 3](eksperimen/exp3_batch_size_32.ipynb) | 20 | 2e-5 | **32 / 32** | [CSV](eksperimen/Hasil%20Running/Hasil%20eksperimen%20batch%20size/) |

## Cara menjalankan di Kaggle

1. Unduh notebook dari tabel, lalu impor ke Kaggle Notebooks. Aktifkan internet untuk mengunduh paket, model, dan dataset. Pilih GPU untuk mempercepat pelatihan.
2. Jalankan sel 1 untuk memasang dependensi. Notebook mengasumsikan PyTorch tersedia. Jika paket pendukung belum tersedia, jalankan `%pip install numpy pandas scikit-learn matplotlib seaborn` di sel tambahan.
3. Jalankan sel 2–8 secara berurutan. Periksa nama model, parameter, dan `OUTPUT_DIR` di sel 3. Di luar Kaggle, ubah direktori ini ke lokasi yang dapat ditulis.
4. Jalankan sel 9 untuk melatih model, sel 10–14 untuk mengevaluasi dan menulis CSV, lalu sel 15 untuk menyimpan model ke `OUTPUT_DIR/saved_model/`.
5. Unduh hasil dari `/kaggle/working/` sebelum sesi berakhir. Ulangi dari awal untuk setiap notebook. Eksperimen tidak memerlukan model hasil baseline.

Sel 1 memakai `pip install -U` tanpa mengunci versi. Catat versi paket dan GPU saat mengulang eksperimen karena hasil dan durasi dapat berubah.

## Hasil pada 2.210 contoh uji

[Analisis eksperimen 1–3](ANALISIS_EKSPERIMEN.md) membahas perubahan prediksi tiap kelas, kemungkinan penyebabnya, dan perbandingan dengan paper SetFit.

| Konfigurasi | Prediksi benar | Akurasi | Presisi makro | Recall makro | F1 makro | F1 tertimbang | Menit pelatihan |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1.251 | 56,61% | 0,5641 | 0,5541 | 0,5580 | 0,5677 | 87,85 |
| Exp 1 | 1.245 | 56,33% | **0,5782** | 0,5426 | 0,5508 | 0,5643 | **22,25** |
| Exp 2 | 1.222 | 55,29% | 0,5551 | 0,5410 | 0,5461 | 0,5550 | 84,14 |
| Exp 3 | **1.258** | **56,92%** | 0,5655 | **0,5560** | **0,5597** | **0,5699** | 105,50 |

- **Exp 1** menghemat 74,7% waktu pelatihan dengan enam prediksi benar lebih sedikit daripada baseline.
- **Exp 2** menghasilkan 29 prediksi benar lebih sedikit daripada baseline pada satu epoch. Pengujian ini belum menjelaskan penyebab penurunan.
- **Exp 3** menambah tujuh prediksi benar dengan tambahan waktu pelatihan 17,65 menit.

Untuk memeriksa akurasi, hitung baris dengan `true_label_id` sama dengan `predicted_label_id` di `test_predictions.csv`, lalu bagi dengan jumlah baris data. Bandingkan hasilnya dengan kolom `Accuracy` di `evaluation_results.csv`. Gunakan `classification_report.csv` untuk metrik per kelas dan `confusion_matrix.csv` untuk memeriksa pasangan kelas yang sering tertukar.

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

[Tunstall et al. (2022), Tabel 2](https://arxiv.org/pdf/2209.11055#page=6) melaporkan tiga hasil yang relevan untuk SST-5. Semua menggunakan metrik akurasi.

| Metode dalam paper | Backbone | Data latih | Akurasi |
|---|---|---:|---:|
| SetFit-MPNet, 8 contoh per kelas | `paraphrase-mpnet-base-v2` | 40 | 43,60% ± 3,0 poin |
| SetFit-MPNet, 64 contoh per kelas | `paraphrase-mpnet-base-v2` | 320 | 51,90% ± 0,6 poin |
| FINETUNE | — | Seluruh data | 59,80% |

Tim menggunakan SetFit dengan `all-mpnet-base-v2`, 8.544 contoh latih, dan 2.210 contoh uji. Selisih berikut dihitung dari akurasi tim dikurangi akurasi paper dalam **poin persentase**. Angka positif berarti akurasi tim lebih tinggi.

| Konfigurasi tim | Akurasi | vs SetFit 8/kelas | vs SetFit 64/kelas | vs FINETUNE penuh | Rasio terhadap 59,80% |
|---|---:|---:|---:|---:|---:|
| Baseline | 56,61% | +13,01 | +4,71 | −3,19 | 94,66% |
| Exp 1 · 5 iterasi | 56,33% | +12,73 | +4,43 | −3,47 | 94,21% |
| Exp 2 · learning rate 1e-5 | 55,29% | +11,69 | +3,39 | −4,51 | 92,47% |
| **Exp 3 · batch size 32** | **56,92%** | **+13,32** | **+5,02** | **−2,88** | **95,19%** |

Rasio dihitung dari akurasi tanpa pembulatan di [CSV hasil evaluasi](eksperimen/Hasil%20Running/) dibagi 59,80%, lalu dikalikan 100.

**Interpretasi.** Exp 3 mengklasifikasikan 1.258 dari 2.210 contoh uji dengan benar, tujuh lebih banyak daripada baseline. Selisihnya 0,32 poin persentase. Pengujian dengan satu seed belum cukup untuk memastikan bahwa kenaikan ini konsisten.

**Batas perbandingan.** Tim memakai sekitar 26,7 kali jumlah contoh latih SetFit 64 per kelas dan backbone yang berbeda. Paper melaporkan rata-rata dan simpangan baku dari 10 split. Selisih 5,02 poin tidak dapat dikaitkan dengan perubahan batch size saja. Baris FINETUNE memakai data penuh dengan metode berbeda. Tabel 2 tidak melaporkan hasil SetFit-MPNet dengan data penuh, sehingga rasio 95,19% hanya memberi konteks dan belum membuktikan pencapaian ambang reproduksi SetFit.
