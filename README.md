# Aplikasi Forecast Penjualan Harian Toko Ritel

Tugas Besar Machine Learning - Part 3  
Mohamad Suryadin Ambu Tuu | NPM 202343501451 | Kelas R7R

Aplikasi web (FastAPI + HTML) yang memuat model LightGBM hasil Part 2 (dataset Rossmann Store Sales).

## Cara menjalankan
1. Letakkan `model_forecast.joblib` (hasil Cell 6 Colab) di folder `model/`.
2. `pip install -r requirements.txt`
3. `uvicorn main:app --reload`
4. Buka http://127.0.0.1:8000

## Struktur
- `main.py` : API FastAPI (`POST /forecast`) dan pemuatan model
- `static/index.html` : antarmuka pengguna (form, grafik, tabel, unduh CSV)
- `model/` : file model

## Catatan
Fitur lag/rata-rata bergerak diisi pengguna (jeda 42 hari sesuai Part 2) dan dipakai sama untuk seluruh rentang tanggal. Minggu dianggap toko tutup (prediksi 0) kecuali dicentang buka.
Gunakan versi scikit-learn dan lightgbm yang sama dengan Colab agar model dapat dimuat.
