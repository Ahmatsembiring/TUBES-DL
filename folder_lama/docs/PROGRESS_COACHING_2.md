> **ARSIP (per 12 Des 2026).** Dokumen ini adalah bahan coaching 9 Des dan tidak lagi mencerminkan status. Checklist dan jadwal di bawah sudah lewat; baseline, E1–E3 sudah selesai. Status terkini: lihat `README.md` (Status Proyek, Hasil Reproduksi, Eksperimen Tambahan).

# Bahan Coaching Clinic 2 — Rabu, 9 Des 2026
Panduan: *Laporan kemajuan dan capaian sementara*. Kumpulan akhir: Senin 14 Des (repo tag v1.0, laporan PDF, slide). Presentasi: Rabu 16 Des (5 menit presentasi + 10 menit tanya jawab).

## Urutan slide yang disarankan (±5 menit)
1. **Paper & masalah** — few-shot text classification tanpa prompt, kenapa SetFit (judul, link arXiv/GitHub).
2. **Metode** — diagram 2 langkah (fine-tune ST kontrastif → LR head), rumus cosine loss, R=20.
3. **Pipeline data & eksperimen** — 6 dataset (Tabel 6), N=8/64, 10 split, metrik (Acc; MCC untuk Amazon CF).
4. **Implementasi** — peta paper→kode (PAPER_TO_CODE.md), struktur repo, tes unit lulus.
5. **Capaian sementara** — tabel hasil vs angka paper + status ambang (dari `aggregate_results.py`).
6. **Temuan & kendala** — dua ketidakcocokan paper vs kode resmi (jumlah pasangan, learning rate), rencana E1–E3.
7. **Rencana ke 14 Des** — jadwal di bawah.

## Checklist sampai Rabu
- [ ] Push repo ke GitHub kelompok, isi URL di README dan notebook.
- [ ] Jalankan di Colab/Kaggle: `cr` N=8 (cepat) → pastikan hasil masuk akal (~88).
- [ ] Jalankan baseline 6 dataset N=8 (lalu N=64 bila sempat) → `aggregate_results.py`.
- [ ] Bandingkan `--lr 2e-5` vs `--lr 1e-3` pada CR N=8 (3 split cukup) untuk bahan analisis.
- [ ] Setiap anggota membaca `trainer.py` dan `pairs.py`; siap menjelaskan baris per baris (nilai individu bergantung ini).

## Pembagian kerja usulan (4 orang)
| Anggota | Fokus |
|---|---|
| A | Menjalankan baseline N=8 (6 dataset) + rekap |
| B | Menjalankan baseline N=64 + rekap |
| C | Eksperimen tambahan E1 (pair-mode) dan E2 (R) |
| D | Eksperimen E3 (lr), laporan IEEE, slide |
Semua anggota: pahami kode inti, kontribusi dicatat di README.

## Jadwal ke pengumpulan akhir
| Tanggal | Target |
|---|---|
| 7–8 Des | Repo di GitHub, run CR N=8, mulai baseline |
| 9 Des | Coaching clinic 2 (laporan kemajuan) |
| 10–11 Des | Baseline lengkap + E1–E3, analisis selisih bila <95% |
| 12–13 Des | Laporan IEEE 4–6 hlm., video YouTube (jumlah penjelas sesuai ukuran kelompok), slide |
| 14 Des 23.59 | Kumpul (repo tag v1.0, PDF, slide). Telat dikurangi 10%/hari |
| 16 Des | Presentasi |
