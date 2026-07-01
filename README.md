# Eksperimen_SML_Adam-Waluyo

Repository eksperimen untuk submission **Membangun Sistem Machine Learning (MSML)**.

Dataset yang digunakan adalah **Customer Churn Dataset** sebagai data primer/sintetis terkontrol untuk studi kasus prediksi pelanggan churn.

## Struktur

```text
Eksperimen_SML_Adam-Waluyo
├── .github/workflows/preprocessing.yml
├── namadataset_raw/customer_churn_raw.csv
├── preprocessing
│   ├── Eksperimen_Adam-Waluyo.ipynb
│   ├── automate_Adam-Waluyo.py
│   └── namadataset_preprocessing
└── requirements.txt
```

## Cara Menjalankan Preprocessing Otomatis

```bash
pip install -r requirements.txt
python preprocessing/automate_Adam-Waluyo.py
```

Output akan tersimpan di:

```text
preprocessing/namadataset_preprocessing/
├── train_preprocessed.csv
├── test_preprocessed.csv
├── customer_churn_preprocessed.csv
├── preprocessor.joblib
└── preprocessing_metadata.json
```
