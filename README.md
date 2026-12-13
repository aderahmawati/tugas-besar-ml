# Customer Churn Prediction System (Tugas Besar Machine Learning)

Aplikasi web prediksi risiko *customer churn* pada layanan telekomunikasi menggunakan model **XGBoost (Tuned)** (`backend/model_churn.pth`) yang dilatih di Google Colab.

**Identitas Mahasiswa:**
- **Nama:** Ade Rahmawati
- **NPM:** 202343501606
- **Kelas:** R7U
- **Mata Kuliah:** Machine Learning

---

## Struktur Proyek

```text
├── backend/
│   ├── main.py              # REST API FastAPI (load model_churn.pth & endpoint prediksi)
│   ├── train_model.py       # Script pelatihan, tuning, dan export model (.pth)
│   ├── model_churn.pth      # Model ML terlatih hasil download dari Google Colab
│   ├── metrics.json         # Hasil evaluasi dan feature importance
│   └── requirements.txt     # Dependensi Python
├── frontend/
│   ├── src/App.vue          # Antarmuka Web UI (Vue.js 3 + Tailwind CSS)
│   ├── package.json
│   └── vite.config.js
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebook/
│   └── Customer_Churn_Training_Colab.ipynb
├── JALANKAN_WEB.bat
└── start_app.ps1
```

## Cara Menjalankan Aplikasi

### Opsi Otomatis (Windows)
Double-click file `JALANKAN_WEB.bat` atau jalankan `start_app.ps1`. Script otomatis menyiapkan virtual environment Python, dependensi Node.js, lalu membuka `http://localhost:5173`.

### Opsi Manual
1. **Backend (FastAPI - Port 8000):**
   ```bash
   cd backend
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn main:app --host 127.0.0.1 --port 8000
   ```
2. **Frontend (Vue.js - Port 5173):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
3. Buka browser ke `http://localhost:5173`.
