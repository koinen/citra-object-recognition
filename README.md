# Citra4 · Pengenalan gestur dan kartu remi

Tugas 4 IF4073 Pemrosesan Citra Digital, Institut Teknologi Bandung

- David Bakti Lodianto (13523083)
- Lutfi Hakim Yusra (13523084)

Citra4 mengenali satu gestur tangan (`rock`, `paper`, `scissors`) atau satu kartu remi terbuka dari 52 kelas. Aplikasi desktop ini menyediakan dua metode untuk setiap persoalan, yaitu HOG dengan SVM linear dan deteksi objek dengan YOLO26s.

## Menjalankan aplikasi

Pasang [uv](https://docs.astral.sh/uv/) dan gunakan Python 3.13. Dari direktori utama repositori, jalankan perintah berikut.

```sh
uv sync --locked
uv run citra4
```

Instalasi pertama memerlukan koneksi internet. Aplikasi dapat melakukan inferensi pada CPU tanpa dataset resmi atau pelatihan ulang. Pastikan keempat berkas model tersedia di direktori `models/`.

| Tab | Classic | YOLO |
| --- | --- | --- |
| Rock–paper–scissors | `rps-classic.joblib` | `rps-yolo.pt` |
| Playing cards | `cards-classic.joblib` | `cards-yolo.pt` |

1. Pilih tab sesuai objek. Klik **Open image…** atau seret satu berkas gambar ke tab.
2. Pilih **Classic** atau **YOLO**, lalu klik **Run**.
3. Baca label dan waktu pemrosesan di bawah pratinjau. Klik gambar pada **Processing steps** untuk memperbesar hasil antara metode klasik. YOLO menampilkan kotak dan skor keyakinan deteksi terbaik. **No recognition** berarti pengenal tidak menghasilkan label.
4. Untuk membandingkan hasil pada citra yang sama, ganti metode dan klik **Run** kembali.

## Lingkungan dan model

Versi yang diuji pada Windows dengan CPython 3.13.3 tercantum di bawah. Daftar dependensi dan versi terkunci tersedia di [pyproject.toml](pyproject.toml) dan [uv.lock](uv.lock).

| Komponen | Versi |
| --- | --- |
| Antarmuka | PySide6 6.12.1 |
| Pengolahan citra | opencv-python 5.1.0.95, NumPy 2.5.5, scikit-image 0.26.0 |
| Klasifikasi klasik | scikit-learn 1.10.0, joblib 1.6.0 |
| Deteksi objek | ultralytics 8.4.237, torch 2.11.0+cu128, torchvision 0.26.0+cu128 |
| Konfigurasi dan grafik | PyYAML 6.0.4, matplotlib 3.11.2 |

Metode klasik memakai HOG pada citra gestur utuh 128 × 128 atau kartu hasil koreksi perspektif 160 × 224, lalu LinearSVC dengan C = 1. Kedua detektor berawal dari `yolo26s.pt` dan dilatih terpisah selama 50 epoch dengan ukuran masukan 640 dan batch 4. Aplikasi menggunakan checkpoint terbaik masing-masing pelatihan dan ambang keyakinan 0,25.

## Evaluasi

Untuk evaluasi, ekstrak [dataset resmi](https://drive.google.com/file/d/1sTB3JpPP7eVHg7659SNgtWsWFWUbVuyT/view?usp=sharing) ke `data/` atau arahkan variabel lingkungan `CITRA4_DATA` ke direktori yang memuat `rock-paper-scissors/` dan `playing-cards/`. Contoh evaluasi validasi pada CPU berikut dapat dijalankan dari direktori utama.

```sh
uv run citra4-eval --problem rps --method classic --split valid
uv run citra4-eval --problem rps --method yolo --split valid --device cpu --confidence-threshold 0.25
```

Gunakan `--problem cards` untuk kartu. Gunakan `--split test` hanya untuk evaluasi akhir dengan parameter tetap. Setiap eksekusi menimpa `metrics.json`, `predictions.csv`, dan `confusion.png` di `results/<problem>/<method>/<split>/`.

### Hasil uji resmi

| Persoalan | Metode | Benar | Akurasi | Macro F1 | ms/citra | mAP50 | mAP50–95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gestur | Classic | 41/69 | 59,42% | 0,5906 | 4,24 | — | — |
| Gestur | YOLO | 65/69 | 94,20% | 0,9491 | 86,15 | 0,9233 | 0,6398 |
| Kartu | Classic | 256/520 | 49,23% | 0,4920 | 7,62 | — | — |
| Kartu | YOLO | 520/520 | 100% | 1,0000 | 95,87 | 1,0000 | 1,0000 |

Waktu rata-rata pada Intel Core i7-12700H mencakup prapemrosesan dan inferensi setelah pemanasan. Pemuatan model, pembacaan berkas, dan visualisasi GUI dikecualikan. Klasifikasi YOLO mengambil deteksi dengan skor tertinggi yang lolos ambang. Satu gestur tanpa deteksi dihitung salah. Evaluasi mAP menggunakan seluruh deteksi hasil pascapemrosesan standar Ultralytics.
