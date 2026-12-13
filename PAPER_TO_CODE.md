# Peta paper SetFit ke notebook SST-5

Acuan utama adalah [*Efficient Few-Shot Learning Without Prompts*, Tunstall dkk. (2022)](https://arxiv.org/pdf/2209.11055). Tim mengadaptasi alur SetFit untuk klasifikasi lima kelas dengan seluruh data latih SST-5. [README](README.md) memuat petunjuk eksekusi, hasil, dan tautan CSV.

## Cara menelusuri implementasi

Buka [notebook baseline](eksperimen/setfit-sst5%20%281%29.ipynb) dan cari judul **Cell 1** hingga **Cell 15**. Nomor di bawah mengikuti judul tersebut, bukan nomor eksekusi Jupyter. Ketiga notebook eksperimen memakai urutan yang sama.

| Acuan | Sel | Kode yang dicari | Peran dalam implementasi |
|---|---:|---|---|
| Persiapan lingkungan | 1–2 | `pip install`, `from setfit import SetFitModel, Trainer, TrainingArguments` | Memasang paket dan mengimpor komponen pelatihan serta evaluasi. |
| §4.4, pengaturan eksperimen | 3 | `set_seed(SEED)`, `MODEL_ID`, `OUTPUT_DIR` | Menentukan seed, model awal, parameter, dan lokasi hasil. |
| §4.1 dan Lampiran A.1, SST-5 | 4 | `load_dataset(DATASET_ID)` | Memuat split train, validation, dan test dari `SetFit/sst5`. |
| Penyiapan data oleh tim | 5–6 | `prepare_dataframe`, `label2id`, `Dataset.from_pandas` | Membersihkan teks kosong, memetakan label, dan membuat dataset untuk Trainer. |
| §3, encoder dan pengklasifikasi | 7 | `SetFitModel.from_pretrained` | Memuat MPNet dengan `labels=class_names` untuk klasifikasi satu label per teks. |
| §3.1, pasangan kontras | 3, 8 | `num_iterations=NUM_ITERATIONS` | Menentukan jumlah iterasi pembentukan pasangan. Library memilih pasangan. |
| §3.1 dan §4.4, pelatihan encoder | 8–9 | `TrainingArguments`, `Trainer`, `trainer.train()` | Meneruskan konfigurasi dan menjalankan pelatihan. Tim mengukur durasi panggilan ini dengan `time.time()`. |
| §3.1, pelatihan pengklasifikasi | 9 | `trainer.train()` | SetFit melatih pengklasifikasi pada embedding teks latih setelah penyesuaian encoder. |
| §3.1, inferensi | 10 | `model.predict`, `y_true`, `y_pred` | Memprediksi teks uji dan menyamakan format ID label sebelum evaluasi. |
| Tabel 2 dan Tabel 6, akurasi SST-5 | 11 | `accuracy_score`, `precision_recall_fscore_support` | Menghitung akurasi serta metrik tambahan makro dan tertimbang. |
| Analisis tambahan tim | 12–13 | `classification_report`, `confusion_matrix` | Mengukur performa tiap kelas dan menghitung kesalahan antar kelas. |
| Penyimpanan hasil | 14–15 | `to_csv`, `model.save_pretrained` | Menulis empat CSV dan menyimpan model ke subfolder `saved_model/`. |

Di sel 5, `class_names` diurutkan secara alfabetis dari `label_text` data latih. Gunakan `id2label` saat membaca prediksi. Urutan ID tidak menunjukkan tingkat sentimen.

## Cara kerja dua tahap SetFit

**1. Penyesuaian encoder.** Dalam §3.1, pasangan teks sekelas mendapat target 1 dan pasangan berbeda kelas mendapat target 0. Encoder yang sama menghasilkan embedding untuk kedua teks. Berikut bentuk matematis loss bawaan yang menghubungkan kemiripan kosinus dan target pasangan.

$$
L = \frac{1}{M}\sum_{i=1}^{M}\left(\cos(f(x_i), f(x'_i))-y_i\right)^2
$$

Di sini $M$ adalah banyaknya pasangan dalam batch, $f$ adalah encoder, dan $y_i$ adalah target pasangan. Notebook memakai loss bawaan SetFit. Pembentukan pasangan, perhitungan loss, dan pembaruan bobot berlangsung di dalam library saat sel 9 berjalan. Menurut [dokumentasi TrainingArguments](https://huggingface.co/docs/setfit/reference/trainer), `num_iterations` yang diisi mengesampingkan `sampling_strategy` untuk menentukan jumlah pasangan. Karena itu, nilai `oversampling` yang tercatat di konfigurasi tidak menentukan jumlah pasangan pada keempat notebook.

**2. Klasifikasi.** Encoder menghasilkan satu embedding per teks. Pengklasifikasi mempelajari hubungan embedding dengan lima label sentimen. Saat inferensi, sel 10 menjalankan kedua komponen melalui `model.predict()`. Notebook memakai [SetFitModel](https://huggingface.co/docs/setfit/reference/main) dengan pengklasifikasi standar regresi logistik dan tidak mengaktifkan head diferensiabel. Nilai `HEAD_EPOCHS=16`, `HEAD_LEARNING_RATE=1e-3`, dan ukuran batch head diteruskan ke konfigurasi. Nilai ini tidak membuktikan bahwa regresi logistik dilatih dengan mini-batch selama 16 epoch.

## Perbedaan terhadap paper

| Aspek | Paper SetFit-MPNet | Baseline tim |
|---|---|---|
| Data latih SST-5 | 8 atau 64 contoh per kelas | Seluruh 8.544 contoh |
| Pengulangan | Rata-rata dan simpangan baku 10 split | Satu seed, 42 |
| Encoder | `paraphrase-mpnet-base-v2` | `all-mpnet-base-v2` |
| Pembentukan pasangan | R = 20 pada prosedur paper | `NUM_ITERATIONS=20` dalam API library, tanpa verifikasi pasangan identik |
| Learning rate encoder (§4.4) | 1e-3 | 2e-5 |
| Batch encoder, panjang maksimum, epoch | 16, 256 token, 1 | 16, 256 token, 1 |

Tim meneruskan data validasi sebagai `eval_dataset` di sel 8. Angka pada README dihitung dari data uji di sel 10–11. Tabel 2 paper melaporkan 43,60% dan 51,90% untuk SetFit-MPNet pada dua skenario *few-shot*. Angka 59,80% berasal dari FINETUNE pada data penuh. Tidak ada baris SetFit-MPNet dengan data penuh di tabel itu yang dapat menjadi pembanding langsung.

## Perubahan dari baseline

Untuk memeriksa setiap eksperimen, bandingkan nilai di sel 3, penggunaannya di sel 8, dan keluaran sel 14. Lokasi berikut berada di bawah `/kaggle/working/`.

| Notebook | Perubahan di sel 3 | Argumen di sel 8 | Direktori keluaran |
|---|---|---|---|
| [Baseline](eksperimen/setfit-sst5%20%281%29.ipynb) | Konfigurasi acuan | Seluruh parameter acuan | `setfit_sst5` |
| [Exp 1](eksperimen/exp1_num_iterations_5.ipynb) | `NUM_ITERATIONS` dari 20 ke 5 | `num_iterations` | `setfit_sst5_exp1_iter5` |
| [Exp 2](eksperimen/exp2_body_lr_1e5.ipynb) | `BODY_LEARNING_RATE` dari 2e-5 ke 1e-5 | `body_learning_rate` | `setfit_sst5_exp2_lr1e5` |
| [Exp 3](eksperimen/exp3_batch_size_32.ipynb) | `BODY_BATCH_SIZE` dan `HEAD_BATCH_SIZE` dari 16 ke 32 | `batch_size=(32, 32)` | `setfit_sst5_exp3_bs32` |

Exp 1 mengubah jumlah iterasi pembentukan pasangan, sementara jumlah epoch encoder tetap satu. Exp 2 mengubah laju pembaruan encoder. Pada Exp 3, perubahan yang dapat ditafsirkan untuk pelatihan kontras adalah ukuran batch encoder. Setiap perbandingan menggunakan satu percobaan per konfigurasi.
