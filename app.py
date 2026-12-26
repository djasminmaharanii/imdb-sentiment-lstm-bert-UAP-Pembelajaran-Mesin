import streamlit as st
import pandas as pd
import numpy as np
import torch
import tensorflow as tf
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import json
import re

# ============================================
# KONFIGURASI HALAMAN
# ============================================
st.set_page_config(
    page_title="IMDb Sentiment Analysis - LSTM vs BERT",
    page_icon="🎬",
    layout="wide"
)

# ============================================
# LOAD MODEL (cache supaya tidak reload tiap interaksi)
# ============================================
@st.cache_resource
def load_bert():
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    model = AutoModelForSequenceClassification.from_pretrained('djasminmaharanii/imdb-bert-sentiment')
    model.eval()
    return tokenizer, model

@st.cache_resource
def load_lstm():
    model = tf.keras.models.load_model('models/lstm_model.keras')
    # Load tokenizer dari data train (perlu refit)
    train_df = pd.read_csv('results/train.csv')
    tokenizer = Tokenizer(num_words=20000, oov_token='<OOV>')
    tokenizer.fit_on_texts(train_df['review_clean'])
    return tokenizer, model

# ============================================
# FUNGSI PREDIKSI
# ============================================
def clean_text(text):
    text = re.sub(r'<.*?>', ' ', str(text))
    return text

def predict_bert(text, tokenizer, model):
    text = clean_text(text)
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=256, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).numpy()[0]
    label = 'positive' if probs[1] > probs[0] else 'negative'
    confidence = float(max(probs))
    return label, confidence, probs

def predict_lstm(text, tokenizer, model):
    text = clean_text(text)
    seq = tokenizer.texts_to_sequences([text])
    seq = pad_sequences(seq, maxlen=300, padding='post', truncating='post')
    prob = model.predict(seq, verbose=0)[0][0]
    label = 'positive' if prob > 0.5 else 'negative'
    confidence = float(prob if prob > 0.5 else 1 - prob)
    return label, confidence, [1 - prob, prob]

# ============================================
# UI
# ============================================
st.title("🎬 IMDb Movie Review Sentiment Analysis")
st.markdown("**Perbandingan LSTM vs BERT** — UAP Pembelajaran Mesin")

tab1, tab2, tab3 = st.tabs(["🔮 Prediksi Sentimen", "📊 Perbandingan Model", "ℹ️ Tentang"])

with tab1:
    st.header("Prediksi Sentimen Ulasan Film")
    st.markdown("Masukkan ulasan film dalam bahasa Inggris, lalu klik **Prediksi**.")

    review_text = st.text_area(
        "Ulasan Film:",
        height=150,
        placeholder="Contoh: This movie was absolutely fantastic! The acting was superb..."
    )

    model_choice = st.radio("Pilih Model:", ["BERT (Akurasi 92.94%)", "LSTM (Akurasi 88.46%)"], horizontal=True)

    if st.button("🔮 Prediksi", type="primary"):
        if not review_text.strip():
            st.warning("Masukkan teks ulasan terlebih dahulu.")
        else:
            with st.spinner("Menganalisis..."):
                if "BERT" in model_choice:
                    tokenizer, model = load_bert()
                    label, conf, probs = predict_bert(review_text, tokenizer, model)
                else:
                    tokenizer, model = load_lstm()
                    label, conf, probs = predict_lstm(review_text, tokenizer, model)

            st.markdown("### Hasil Prediksi")
            col1, col2 = st.columns(2)
            with col1:
                emoji = "😊" if label == "positive" else "😞"
                st.metric("Sentimen", f"{emoji} {label.upper()}")
            with col2:
                st.metric("Confidence", f"{conf*100:.2f}%")

            st.markdown("### Probabilitas")
            prob_df = pd.DataFrame({
                'Sentimen': ['negative', 'positive'],
                'Probabilitas': [f"{probs[0]*100:.2f}%", f"{probs[1]*100:.2f}%"]
            })
            st.table(prob_df)

            st.bar_chart(pd.DataFrame({'Probabilitas': probs}, index=['negative', 'positive']))

with tab2:
    st.header("Perbandingan Model")
    try:
        comparison = pd.read_csv('results/model_comparison.csv')
        st.dataframe(comparison, use_container_width=True)
        st.image('results/model_performance_comparison.png', caption='Bar Chart Perbandingan')
        st.image('results/lstm_training_history.png', caption='LSTM Training History')
    except Exception as e:
        st.warning(f"File perbandingan belum tersedia: {e}")

    st.markdown("""
    ### Kesimpulan
    - **BERT** unggul ~4.5 poin di accuracy dan F1-Score dibanding LSTM
    - **BERT** dilatih dengan subset 20.000 data (keterbatasan CPU), **LSTM** full 40.000
    - Meskipun dengan subset lebih kecil, BERT tetap unggul signifikan
    - Trade-off: BERT lebih berat (109M parameter, ~4 jam training di CPU) vs LSTM ringan (~6.5 menit)
    """)

with tab3:
    st.header("Tentang Proyek")
    st.markdown("""
    **Proyek:** UAP Pembelajaran Mesin — Sentiment Analysis of IMDb Movie Reviews

    **Dataset:** [IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

    **Model:**
    - LSTM (TensorFlow/Keras) — Accuracy 88.46%
    - BERT (PyTorch/HuggingFace) — Accuracy 92.94%

    **Tech Stack:** Python, TensorFlow, PyTorch, HuggingFace Transformers, Streamlit

    **Developer:** R A. Djasmin Irdina Dzikra Maharani — 202510370110265
    """)