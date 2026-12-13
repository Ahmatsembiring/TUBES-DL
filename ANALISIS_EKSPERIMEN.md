# Analisis tiga eksperimen SetFit pada SST-5

**Batch 32 memberikan akurasi tertinggi, sedangkan 5 iterasi memberikan penghematan waktu terbesar.** Selisih akurasi kedua konfigurasi itu hanya 13 prediksi benar pada 2.210 ulasan. Pemilihan konfigurasi bergantung pada biaya pelatihan dan kelas sentimen yang perlu dikenali dengan baik.

## Hasil dibandingkan dengan baseline

Semua eksperimen menggunakan 8.544 contoh latih, encoder `all-mpnet-base-v2`, satu epoch encoder, dan seed 42. Selisih dihitung dari nilai CSV sebelum pembulatan. Satuan perubahan akurasi dan F1 adalah poin persentase.

| Konfigurasi | Akurasi | Δ akurasi | F1 makro | Δ F1 makro | Menit | Salah → benar | Benar → salah |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 56,61% | — | 55,80% | — | 87,85 | — | — |
| Exp 1 · 5 iterasi | 56,33% | −0,27 | 55,08% | −0,72 | 22,25 | 204 | 210 |
| Exp 2 · LR 1e-5 | 55,29% | −1,31 | 54,61% | −1,19 | 84,14 | 124 | 153 |
| Exp 3 · batch 32 | 56,92% | +0,32 | 55,97% | +0,17 | 105,50 | 139 | 132 |

Dua kolom terakhir membandingkan prediksi untuk ulasan yang sama dengan baseline. Teks dan label acuan cocok di seluruh baris [berkas prediksi](eksperimen/Hasil%20Running/). Selisih kedua kolom menunjukkan perubahan bersih jumlah prediksi benar.

### Perubahan prediksi benar menurut kelas asli

| Kelas | Jumlah uji | Benar pada baseline | Δ Exp 1 | Δ Exp 2 | Δ Exp 3 |
|---|---:|---:|---:|---:|---:|
| Sangat negatif | 279 | 134 | −18 | −3 | −3 |
| Negatif | 633 | 373 | +15 | −12 | +5 |
| Netral | 389 | 171 | +30 | −6 | +4 |
| Positif | 510 | 320 | +21 | +1 | +1 |
| Sangat positif | 399 | 253 | −54 | −9 | 0 |
| **Total** | **2.210** | **1.251** | **−6** | **−29** | **+7** |

Angka per kelas berasal dari diagonal `confusion_matrix.csv` setiap eksperimen dikurangi diagonal baseline. Angka ini mengukur perubahan jumlah prediksi benar, sedangkan F1 juga memperhitungkan contoh kelas lain yang salah masuk ke kelas tersebut.

## Eksperimen 1 · Iterasi pembentukan pasangan turun dari 20 ke 5

**Mengapa lebih cepat?** Menurut [dokumentasi SetFit](https://huggingface.co/docs/setfit/reference/trainer), `num_iterations` mengatur banyaknya pasangan yang dihasilkan untuk pelatihan kontras. Menurunkannya menjadi seperempat mengurangi pekerjaan encoder. Durasi turun 65,60 menit atau 74,7%, sementara jumlah epoch tetap satu.

**Mengapa akurasi turun meskipun presisi makro naik?** Tiga kelas tengah memperoleh 66 prediksi benar tambahan, tetapi kedua kelas ekstrem kehilangan 72. Kesalahan paling menonjol terjadi saat ulasan sangat positif diprediksi positif, meningkat dari 127 menjadi 178. Model lebih jarang memprediksi sangat positif (367 menjadi 275 kali). Presisi kelas itu naik dari 68,94% menjadi 72,36%, tetapi recall turun dari 63,41% menjadi 49,87%. Artinya, ketika model memilih label sangat positif, pilihannya lebih sering tepat, tetapi lebih banyak ulasan sangat positif terlewat.

Lebih sedikit pasangan mungkin mengurangi kesempatan encoder mempelajari perbedaan intensitas sentimen. Dugaan ini perlu diperiksa melalui variasi seed dan pemeriksaan pasangan latih. Konfigurasi ini cocok untuk uji cepat, dengan risiko kehilangan ulasan berintensitas tinggi.

## Eksperimen 2 · Learning rate encoder turun dari 2e-5 ke 1e-5

**Mengapa hasil turun?** Model kehilangan 29 prediksi benar. Penurunan terbesar terjadi pada kelas negatif (−12) dan sangat positif (−9). Kesalahan negatif menjadi netral naik dari 149 menjadi 166. Kelas positif justru mendapat satu prediksi benar tambahan. Dampaknya berbeda antarkelas.

Dengan satu epoch dan jumlah iterasi tetap, learning rate yang lebih kecil memperkecil skala langkah pembaruan bobot untuk gradien yang sama. Encoder mungkin memerlukan lebih banyak langkah untuk menyesuaikan diri dengan SST-5. Hasil uji saja belum membuktikan bahwa pelatihan belum konvergen. Untuk memeriksanya, bandingkan kurva loss dan metrik validasi pada beberapa epoch untuk kedua learning rate. Waktu hanya berkurang 3,71 menit karena konfigurasi ini tetap memproses jumlah pasangan yang sama.

## Eksperimen 3 · Ukuran batch naik dari 16 ke 32

**Mengapa hasil naik?** Kelas negatif, netral, dan positif secara bersama memperoleh sepuluh prediksi benar tambahan. Kelas sangat negatif kehilangan tiga dan kelas sangat positif tetap. Kesalahan negatif menjadi netral berkurang dari 149 menjadi 136. Sebaliknya, kesalahan netral menjadi positif naik dari 84 menjadi 93. Perbaikan bersih berjumlah tujuh ulasan.

Batch yang lebih besar merata-ratakan gradien atas lebih banyak pasangan per langkah dan dapat mengurangi variasi gradien. Jumlah langkah per epoch juga berkurang. Data yang tersedia belum menunjukkan mekanisme mana yang berperan. Durasi justru naik 17,65 menit atau 20,1%. Tanpa catatan pemakaian GPU dan waktu per langkah, penyebab kenaikan durasi belum dapat dipastikan. Sebanyak 139 kesalahan diperbaiki tetapi 132 prediksi yang sebelumnya benar menjadi salah. Ulangi dengan beberapa seed sebelum menyimpulkan keunggulan batch 32 konsisten.

## Perbandingan dengan paper asli

[Tunstall dkk., Tabel 2](https://arxiv.org/pdf/2209.11055#page=6) melaporkan akurasi SST-5 untuk SetFit-MPNet dengan 8 dan 64 contoh per kelas serta FINETUNE dengan data penuh. Tabel berikut menunjukkan akurasi tim dikurangi akurasi paper dalam poin persentase.

| Konfigurasi | SetFit 8/kelas (43,60%) | SetFit 64/kelas (51,90%) | FINETUNE penuh (59,80%) |
|---|---:|---:|---:|
| Baseline | +13,01 | +4,71 | −3,19 |
| Exp 1 | +12,73 | +4,43 | −3,47 |
| Exp 2 | +11,69 | +3,39 | −4,51 |
| Exp 3 | +13,32 | +5,02 | −2,88 |

Ketiga eksperimen melampaui angka SetFit few-shot. Namun, tim melatih model dengan sekitar 26,7 kali jumlah contoh pada skenario 64 per kelas (8.544 dibanding 320). Model juga memakai checkpoint MPNet berbeda dan satu seed, sedangkan paper merata-ratakan 10 split. Karena baseline tim sendiri sudah 4,71 poin di atas SetFit 64 per kelas, kenaikan yang teramati ketika mengubah batch hanya 0,32 poin dari baseline. Selisih 5,02 poin terhadap paper mencakup seluruh perbedaan protokol.

FINETUNE merupakan metode lain dengan data penuh. Rasio Exp 3 terhadap angka itu sebesar 95,19% hanya menunjukkan kedekatan numerik. Tabel 2 tidak menyediakan hasil SetFit-MPNet dengan data penuh yang setara. Perbandingan F1, presisi, dan recall dibatasi pada hasil tim karena tabel paper menggunakan akurasi untuk SST-5.

Lihat [konfigurasi dan hasil](README.md) serta [pemetaan metode ke kode](PAPER_TO_CODE.md).
