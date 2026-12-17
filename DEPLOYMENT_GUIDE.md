# Panduan Deployment Backend — Pindad Virtual Assistant (CAKRA)

Panduan ini disusun untuk tim deployment server PT Pindad guna menjalankan backend versi terbaru yang sudah bermigrasi dari Chroma Cloud ke **ChromaDB lokal**, menggunakan embedding **`BAAI/bge-m3`**, serta mendukung **LLM lokal (Ollama)** maupun **Mistral API**.

---

## Ringkasan Perubahan Versi Terbaru

- **Vector Database:** Pindah dari Chroma Cloud (yang *wind-down* Desember 2026) ke **ChromaDB lokal (`./chroma_db`)**. Tidak lagi membutuhkan `CHROMA_API_KEY`, `CHROMA_TENANT`, atau `CHROMA_DATABASE`.
- **Model Embedding:** Menggunakan **`BAAI/bge-m3`** (berjalan lokal, multilingual/bahasa Indonesia, 1024 dimensi).
- **LLM Fleksibel (`LLM_PROVIDER`):** Mendukung **LLM lokal via Ollama** (`qwen2.5:7b`, bebas limit token & 100% privat) atau **Mistral API** (`ministral-8b-latest` / `mistral-large-latest`), cukup diatur lewat `.env`.
- **Keamanan Admin:** Endpoint `/faqs`, `/stats`, dan `/unanswered` kini wajib autentikasi header `X-Admin-Token`.
- **Alur Upload PDF:** Ekstraksi dan validasi PDF dilakukan sebelum menghapus indeks lama, serta catatan dokumen di `documents_db.json` otomatis diperbarui tanpa duplikasi.

---

## Prasyarat Server

- **Python 3.10 – 3.12** dan `pip`
- **Spesifikasi minimum:**
  - **Mode LLM Lokal (Ollama + `qwen2.5:7b` + `BAAI/bge-m3`):** RAM minimal **16 GB** (sangat disarankan GPU NVIDIA VRAM >= 8 GB agar respons cepat).
  - **Mode Mistral API + `BAAI/bge-m3`:** RAM minimal **8 GB** (tanpa GPU sudah cukup).
- **Koneksi internet** saat instalasi awal (untuk `pip install`, unduh `BAAI/bge-m3` ~2,2 GB, dan `ollama pull`). Setelah selesai, mode LLM lokal dapat berjalan 100% offline.

---

## Langkah Deployment di Server (Linux)

### 1. Ambil Kode & Install Dependency Python

```bash
git clone https://github.com/mhmdariqn/PindadsChatbot.git
cd PindadsChatbot

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> Jika repository sudah pernah di-clone sebelumnya, cukup jalankan:
> ```bash
> git pull origin main
> source venv/bin/activate
> pip install -r requirements.txt
> ```

### 2. Install Ollama *(Lewati jika memakai mode Mistral API)*

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:7b
```

Verifikasi service Ollama berjalan di port `11434`:

```bash
curl http://localhost:11434/api/tags
```

*(Opsional: jika server memakai GPU >= 12–16 GB, Anda juga bisa menggunakan `qwen2.5:14b` atau `mistral-nemo:12b`; jika CPU-only dengan RAM terbatas, gunakan `qwen2.5:3b`.)*

### 3. Konfigurasi File `.env`

Buat file `.env` di root folder backend, lalu pilih salah satu konfigurasi berikut:

#### Opsi A — Mode 100% Lokal / Tanpa Limit Token *(Direkomendasikan untuk Server Internal)*

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_BASE_URL=http://localhost:11434

EMBED_MODEL=BAAI/bge-m3
CHROMA_DB_PATH=./chroma_db
ADMIN_SECRET=ganti_dengan_password_admin_kuat
MAX_UPLOAD_MB=10
```

#### Opsi B — Mode Mistral API *(Jika Server Tanpa GPU / RAM Terbatas)*

```env
LLM_PROVIDER=mistral
MISTRAL_API_KEY=isi_api_key_mistral_disini
MISTRAL_MODEL=ministral-8b-latest

EMBED_MODEL=BAAI/bge-m3
CHROMA_DB_PATH=./chroma_db
ADMIN_SECRET=ganti_dengan_password_admin_kuat
MAX_UPLOAD_MB=10
```

> Jika akun Mistral sudah di-upgrade ke paket berbayar, `MISTRAL_MODEL` dapat diubah ke `mistral-large-latest` tanpa mengubah kode.

### 4. Restore Data Awal ke ChromaDB Lokal *(Jalankan 1 Kali Saja)*

Jika ingin divisi `HCM` langsung ikut ter-index bersama 4 divisi lainnya (`MRO`, `TJSL`, `K3LH`, `SCM`), letakkan file `FAQ_HCM_All.pdf` di folder `data/`, lalu jalankan:

```bash
python restore_chroma_backup.py
```

- Pada eksekusi pertama, Python akan otomatis mengunduh model `BAAI/bge-m3` (~2,2 GB) ke cache lokal lalu membangun folder `./chroma_db` berdimensi **1024** dari `backup_chroma_pindad.json` dan `data/FAQ_HCM_All.pdf`.
- Jika `FAQ_HCM_All.pdf` belum ada di folder `data/`, divisi `HCM` dapat di-upload menyusul melalui Admin Dashboard.
- Jika koneksi ke HuggingFace sering terputus saat mengunduh model, jalankan dengan:
  ```bash
  HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 python restore_chroma_backup.py
  ```

> **PERINGATAN:** Skrip `restore_chroma_backup.py` **hanya dijalankan satu kali saat deploy awal**. Jangan dijalankan ulang setelah admin mulai mengunggah dokumen baru dari dashboard karena akan menimpa ulang koleksi `HCM`, `MRO`, `TJSL`, `K3LH`, dan `SCM` ke data backup lama.

### 5. Jalankan Server Backend

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --no-server-header
```

Untuk lingkungan produksi, disarankan menjalankan `uvicorn` menggunakan `systemd` atau `supervisor` agar otomatis hidup kembali jika server restart, dan arahkan reverse proxy (Nginx) ke `http://127.0.0.1:8000`.

---

## Checklist Verifikasi Setelah Deploy

1. **Cek daftar divisi:**
   ```bash
   curl http://127.0.0.1:8000/divisions
   ```
   Harus mengembalikan HTTP `200` berisi 5 divisi resmi (`HCM`, `MRO`, `TJSL`, `SCM`, `K3LH`).

2. **Cek proteksi endpoint admin:**
   ```bash
   curl -i http://127.0.0.1:8000/stats
   ```
   Harus mengembalikan HTTP `401 Unauthorized`.

3. **Tes chat lewat Frontend:**
   Buka halaman chat divisi `HCM` dan `MRO`, kirim pertanyaan uji coba, pastikan jawaban muncul dengan benar.

4. **Tes Admin Dashboard:**
   Login dengan akun admin (`admin@pindad.com`), verifikasi daftar divisi, grafik statistik, serta fitur tambah divisi dan upload PDF FAQ.

---

## Operasional & Backup Rutin

- **Penambahan divisi & FAQ baru:** Dilakukan langsung dari Admin Dashboard. Backend otomatis membuat koleksi baru di `./chroma_db` dan meng-embedding PDF dengan `BAAI/bge-m3` tanpa perlu menjalankan skrip manual.
- **Data persisten yang wajib di-backup berkala** (dan jangan dihapus saat update kode):
  - `./chroma_db/` — vector database lokal
  - `./data/` — file PDF asli yang diunggah admin
  - File database JSON: `divisions_db.json`, `documents_db.json`, `faqs_db.json`, `users_db.json`, `stats_db.json`, `unanswered_db.json`
