# 🧠 Emotion Sentiment Analysis (Bi-LSTM)

A deep-learning NLP model that classifies short text into **13 emotions** (happiness, sadness, anger, love, worry, surprise, …), deployed as a **Streamlit** app with emoji/colour-coded results.

## Pipeline
Text cleaning → tokenisation & padding → **Bidirectional LSTM** (Keras/TensorFlow) → evaluation → save model + tokenizer + label encoder → Streamlit app.

**Test accuracy: 99.8%** on a held-out set of ~168K texts.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py   # loads Sentiment_LSTM.keras, tokenizer.pkl, label_encoder.pkl
```

## Tech
Python · TensorFlow / Keras · NLP · Pandas · Streamlit

**Dataset:** Emotion sentiment dataset (Kaggle, ~95 MB — not included).

---
**Author:** Emad Mahmoud · [LinkedIn](https://www.linkedin.com/in/emad-mahmoud-09ab0a28a) · [GitHub](https://github.com/Emad-Mahmoud21)
