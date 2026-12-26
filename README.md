# 🎬 IMDb Movie Review Sentiment Analysis — LSTM vs BERT

**UAP Pembelajaran Mesin — Universitas Muhammadiyah Malang**

---

## 📋 Overview

Proyek ini membandingkan dua arsitektur deep learning untuk **klasifikasi sentimen ulasan film IMDb**:

1. **LSTM (Long Short-Term Memory)** — dibangun dengan TensorFlow/Keras
2. **BERT (Bidirectional Encoder Representations from Transformers)** — dibangun dengan PyTorch/HuggingFace Transformers

Kedua model dilatih pada dataset **IMDb Dataset of 50K Movie Reviews** dan dievaluasi pada test set 5.000 data. Aplikasi web interaktif dibangun menggunakan **Streamlit** dan dapat diakses secara publik.

### 🎓 Academic Context

- **Developer:** R A. Djasmin Irdina Dzikra Maharani
- **NIM:** 202510370110265
- **Course:** Pembelajaran Mesin (UAP)
- **Institution:** Universitas Muhammadiyah Malang
- **Theme:** Technology
- **Data Type:** Text


---

## 📊 Dataset

| Attribute | Description |
|---|---|
| Dataset | IMDb Dataset of 50K Movie Reviews |
| Source | [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) |
| Total Data | 50.000 ulasan |
| Classes | 2 (positive, negative) |
| Distribution | Seimbang (25.000 positive, 25.000 negative) |
| Split | Train 40.000 / Val 5.000 / Test 5.000 (80/10/10) |

### Data Preprocessing

- Pembersihan tag HTML (`<br />`) menggunakan regex
- Label encoding: `positive` → 1, `negative` → 0
- Stratified split 80/10/10 dengan `random_state=42`


---

## 🏗️ Model Architecture

### 1️⃣ LSTM (TensorFlow/Keras)

Embedding(20000, 128) -> Bidirectional(LSTM(64)) -> Dropout(0.5) -> Dense(32, ReLU) -> Dropout(0.3) -> Dense(1, Sigmoid)
- **Tokenisasi:** 20.000 kata paling sering, max length 300
- **Training:** Full 40.000 data, batch size 128, max 5 epoch, EarlyStopping (patience=2)
- **Optimizer:** Adam, loss binary crossentropy

### 2️⃣ BERT (PyTorch/HuggingFace)

bert-base-uncased (109M params, pretrained) -> Classification Head (2 classes)
- **Tokenizer:** `bert-base-uncased`, max length 256
- **Training:** Subset 20.000 data (10.000 positif + 10.000 negatif), batch size 32, 1 epoch
- **Optimizer:** AdamW, lr=2e-5
- **Catatan:** Subset digunakan karena keterbatasan komputasi CPU (training full 40.000 di CPU membutuhkan waktu >4 jam)

---

## 📈 Hasil dan Analisis

### Perbandingan Metrik (Test Set 5.000 data)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **LSTM** | 0.8846 | 0.8660 | 0.9100 | 0.8875 |
| **BERT** | **0.9294** | **0.9166** | **0.9448** | **0.9305** |

### Selisih (BERT − LSTM)

- **Accuracy:** +4.48%
- **F1-Score:** +4.30%

### Confusion Matrix

**LSTM:**
| | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 2.148 | 352 |
| **Actual Positive** | 225 | 2.275 |

**BERT:**
| | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 2.285 | 215 |
| **Actual Positive** | 138 | 2.362 |

### Analisis

- **BERT unggul ~4.5 poin** di accuracy dan F1-Score dibanding LSTM
- BERT lebih baik menangkap konteks kalimat karena mekanisme **self-attention**
- LSTM dilatih dengan **full 40.000 data**, BERT hanya **subset 20.000 data**
- Meskipun dengan subset lebih kecil, BERT tetap unggul signifikan
- **Trade-off:** BERT lebih berat (109M parameter, ~4 jam training di CPU) vs LSTM lebih ringan (~6.5 menit training di CPU)
- **Model terbaik untuk deployment:** BERT (akurasi tertinggi)

### Visualisasi

- `results/model_performance_comparison.png` — Bar chart perbandingan metrik
- `results/lstm_training_history.png` — Grafik training history LSTM
- `results/lstm_confusion_matrix.png` — Confusion matrix LSTM
- `results/bert_confusion_matrix.png` — Confusion matrix BERT
- `results/class_distribution.png` — Distribusi kelas
- `results/word_count_distribution.png` — Distribusi panjang ulasan

### Visualisasi Hasil

![Perbandingan Metrik LSTM vs BERT](results/model_performance_comparison.png)

![Training History LSTM](results/lstm_training_history.png)

![Confusion Matrix LSTM](results/lstm_confusion_matrix.png)

![Confusion Matrix BERT](results/bert_confusion_matrix.png)

![Distribusi Kelas](results/class_distribution.png)

![Distribusi Panjang Ulasan](results/word_count_distribution.png)

---

## 🚀 Installation

### Prerequisites

- Python 3.10+ (developed with Python 3.13.14)
- Git
- Visual Studio Code (optional, for notebook development)

### Step 1: Clone Repository

git clone https://github.com/djasminmaharanii/imdb-sentiment-lstm-bert-UAP-Pembelajaran-Mesin.git
cd imdb-sentiment-lstm-bert-UAP-Pembelajaran-Mesin

### Step 2: Create Virtual Environment

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/Mac:
source .venv/bin/activate

### Step 3: Install Dependencies

pip install -r requirements.txt

### Step 4: Download Dataset (untuk reproduksi training)

Download dari [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews), letakkan di `data/IMDB Dataset.csv`.

### Step 5: Run the Application

streamlit run app.py

Buka `http://localhost:8501` di browser.

### Step 6: Reproducing Training (optional)

Jalankan notebook secara berurutan:
1. `notebooks/01_eda.ipynb` — Exploratory Data Analysis
2. `notebooks/02_preprocessing.ipynb` — Data splitting
3. `notebooks/03_lstm.ipynb` — LSTM training
4. `notebooks/04_bert.ipynb` — BERT training
5. `notebooks/05_evaluation.ipynb` — Model comparison

---

## 🌐 Live Demo

**Public demo:** [IMDb Sentiment Analysis — Streamlit](https://imdb-sentiment-lstm-bert-uap-pembelajaran-mesin-duukasand4vuqq.streamlit.app)


**Local demo:** `http://localhost:8501` (setelah menjalankan `streamlit run app.py`)

### Fitur Web Application

- 🔮 **Prediksi Sentimen** — input ulasan film, pilih model (BERT/LSTM), lihat hasil + confidence + probabilitas
- 📊 **Perbandingan Model** — tabel metrik, bar chart, training history
- ℹ️ **Tentang** — informasi proyek, dataset, model, developer

---

## 📁 Project Structure
```
imdb-sentiment-lstm-bert-UAP-Pembelajaran-Mesin/
├── .streamlit/
│   └── config.toml
├── data/
│   └── IMDB Dataset.csv
├── models/
│   ├── bert_model/
│   └── lstm_model.keras
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_lstm.ipynb
│   ├── 04_bert.ipynb
│   └── 05_evaluation.ipynb
├── results/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| **Deep Learning** | TensorFlow 2.22, PyTorch 2.16, HuggingFace Transformers 4.57 |
| **Data Processing** | pandas, numpy, scikit-learn |
| **Visualization** | matplotlib |
| **Web Framework** | Streamlit 1.69 |
| **Development** | Python 3.13, VS Code, Jupyter Notebook |

---

## 📚 References

- [IMDb Dataset of 50K Movie Reviews — Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation.
- Devlin, J., et al. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- [TensorFlow Documentation](https://tensorflow.org)
- [HuggingFace Transformers Documentation](https://huggingface.co/docs/transformers)
- [Streamlit Documentation](https://docs.streamlit.io)

---

## 👩‍💻 Developer

**R A. Djasmin Irdina Dzikra Maharani**
- NIM: 202510370110265
- Institution: Universitas Muhammadiyah Malang
- Course: Pembelajaran Mesin (UAP)
- GitHub: [@djasminmaharanii](https://github.com/djasminmaharanii)

---

## 📝 License

MIT License — see [LICENSE](LICENSE) file for details.

Dataset IMDb is subject to its original license from Kaggle.

---

**⭐ Star this repository if you found it helpful!**

Made for UAP Pembelajaran Mesin — Universitas Muhammadiyah Malang, 2026.