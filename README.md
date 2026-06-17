# Obesity Classification Web App - Revisi Tampilan

Project ini merupakan aplikasi web klasifikasi tingkat obesitas menggunakan Streamlit.
Pipeline model mengikuti opsi 2, yaitu disamakan dengan notebook model asli per orang.

## Isi revisi terbaru

1. Model SVM sekarang tetap menampilkan tabel **Probabilitas Prediksi**.
2. Field input berikut sudah diganti dari slider menjadi input manual seperti form:
   - Konsumsi air harian
   - Frekuensi aktivitas fisik (FAF)
   - Waktu penggunaan teknologi (TUE)
   - Frekuensi konsumsi sayur (FCVC)
   - Jumlah makan utama per hari (NCP)
3. Label **Konsumsi air harian (CH2O)** diganti menjadi **Konsumsi air harian**.

## Struktur folder

```text
obesity_ml_web_project_REVISI_TAMPILAN_SVM_PROBA/
│
├── app.py
├── obesity_data.csv
├── requirements.txt
├── README.md
├── train_obesity_models.py
├── train_obesity_models_fast.py
├── Obesity_Classification_Assessment_OPSI_2_PIPELINE_MODEL_ASLI.ipynb
│
└── models/
    ├── obesity_model_bundle.pkl
    ├── knn_model.pkl
    ├── svm_model.pkl
    ├── dt_model.pkl
    └── nn_model.pkl
```

## Cara menjalankan aplikasi

### 1. Buka folder project

Buka terminal di folder project yang berisi file `app.py` dan `requirements.txt`.

### 2. Buat virtual environment

```bash
python -m venv venv
```

### 3. Jalankan tanpa aktivasi virtual environment

Cara ini paling aman di PowerShell karena tidak perlu menjalankan file `Activate.ps1`.

```bash
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

### 4. Alternatif jika memakai Command Prompt

```cmd
venv\Scripts\activate.bat
pip install -r requirements.txt
streamlit run app.py
```

### 5. Alternatif jika memakai PowerShell dan ingin aktivasi venv

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Jika PowerShell menolak aktivasi karena script policy, jalankan:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Lalu ulangi:

```powershell
.\venv\Scripts\Activate.ps1
```

## Training ulang model

Training cepat memakai best parameter dari notebook asli:

```bash
python train_obesity_models_fast.py
```

Training full GridSearchCV:

```bash
python train_obesity_models.py
```

## Catatan SVM

Model SVM pada pipeline ini memakai parameter terbaik dari notebook asli. Karena model SVM tersebut tidak disimpan dengan `probability=True`, Streamlit tidak bisa memakai `predict_proba()` secara langsung. Supaya tampilan aplikasi tetap konsisten dengan model lain, tabel probabilitas SVM dihitung dari `decision_function()` lalu dinormalisasi menggunakan softmax.
