"""
Emotion Sentiment Analyzer — Streamlit deployment for the Bi-LSTM model
trained in Sentiment_Analysis_LSTM.ipynb.

Expects these three artifacts (produced at the end of the notebook) to sit
next to this file:
    Sentiment_LSTM.keras
    tokenizer.pkl
    label_encoder.pkl
"""

import pickle
import re
import string
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Emotion Analyzer",
    page_icon="🧠",
    layout="centered",
)

EMOTION_STYLE = {
    "anger":      {"emoji": "😠", "color": "#E63946"},
    "boredom":    {"emoji": "🥱", "color": "#8D99AE"},
    "empty":      {"emoji": "🫥", "color": "#B0A8B9"},
    "enthusiasm": {"emoji": "🤩", "color": "#F4A261"},
    "fun":        {"emoji": "😄", "color": "#FFB703"},
    "happiness":  {"emoji": "😊", "color": "#FFD60A"},
    "hate":       {"emoji": "🤬", "color": "#9D0208"},
    "love":       {"emoji": "❤️", "color": "#E76F51"},
    "neutral":    {"emoji": "😐", "color": "#6C757D"},
    "relief":     {"emoji": "😌", "color": "#90BE6D"},
    "sadness":    {"emoji": "😢", "color": "#457B9D"},
    "surprise":   {"emoji": "😲", "color": "#A663CC"},
    "worry":      {"emoji": "😟", "color": "#577590"},
}

SAMPLE_COMMENTS = [
    "I am so proud and happy about this achievement",
    "I can't stop crying, I miss him so much",
    "This news makes me absolutely furious",
    "I am really scared about the exam tomorrow",
    "Honestly I don't feel anything about this at all",
    "OMG I did not expect that plot twist!",
    "You mean everything to me, I love you so much",
    "This meeting could have been an email, so boring",
]

st.markdown(
    """
    <style>
    .result-card {
        padding: 1.6rem;
        border-radius: 16px;
        text-align: center;
        margin: 1rem 0 1.5rem 0;
    }
    .result-emoji { font-size: 3.2rem; }
    .result-label { font-size: 1.6rem; font-weight: 700; margin-top: .2rem; text-transform: capitalize; }
    .result-conf  { font-size: .95rem; opacity: .85; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Load model + preprocessing artifacts (cached, loaded once)
# ----------------------------------------------------------------------
ARTIFACT_DIR = Path(__file__).parent


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    import nltk
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)

    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    model = load_model(ARTIFACT_DIR / "Sentiment_LSTM.keras")
    with open(ARTIFACT_DIR / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open(ARTIFACT_DIR / "label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    return model, tokenizer, encoder, stop_words, lemmatizer, pad_sequences


MAX_LENGTH = 100


def clean_text(text, stop_words, lemmatizer):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    words = [w for w in text.split() if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)


def predict(text, model, tokenizer, encoder, stop_words, lemmatizer, pad_sequences):
    cleaned = clean_text(text, stop_words, lemmatizer)
    seq = tokenizer.texts_to_sequences([cleaned])
    seq = pad_sequences(seq, maxlen=MAX_LENGTH, padding="post", truncating="post")
    probs = model.predict(seq, verbose=0)[0]
    order = np.argsort(probs)[::-1]
    ranked = [(encoder.classes_[i], float(probs[i])) for i in order]
    return ranked


# ----------------------------------------------------------------------
# Guard: artifacts missing
# ----------------------------------------------------------------------
missing = [
    name
    for name in ("Sentiment_LSTM.keras", "tokenizer.pkl", "label_encoder.pkl")
    if not (ARTIFACT_DIR / name).exists()
]
if missing:
    st.title("🧠 Emotion Analyzer")
    st.error(
        "Missing model artifacts: " + ", ".join(missing) +
        "\n\nRun the last cells of `Sentiment_Analysis_LSTM.ipynb` "
        "(the `model.save(...)` / `pickle.dump(...)` cells) and place the "
        "generated files in this same folder, then restart the app."
    )
    st.stop()

model, tokenizer, encoder, stop_words, lemmatizer, pad_sequences = load_artifacts()

if "history" not in st.session_state:
    st.session_state.history = []

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("🧠 Emotion Analyzer")
st.caption("Bidirectional LSTM · 13 emotions · trained on ~840K labeled sentences")

tab_live, tab_batch = st.tabs(["✍️ Try it yourself", "📋 Batch test"])

# ----------------------------------------------------------------------
# Tab 1 — live single-comment prediction
# ----------------------------------------------------------------------
with tab_live:
    st.markdown("Type any sentence and see what emotion the model picks up.")

    chip_cols = st.columns(4)
    for i, sample in enumerate(SAMPLE_COMMENTS[:4]):
        if chip_cols[i % 4].button(sample.split(",")[0][:22] + "…", key=f"chip_{i}", use_container_width=True):
            st.session_state.live_text = sample

    text = st.text_area(
        "Your comment",
        value=st.session_state.get("live_text", ""),
        placeholder="e.g. I just got promoted and I can't stop smiling!",
        height=100,
        key="live_text",
    )

    go = st.button("Analyze emotion", type="primary", use_container_width=True)

    if go and text.strip():
        ranked = predict(text, model, tokenizer, encoder, stop_words, lemmatizer, pad_sequences)
        top_label, top_conf = ranked[0]
        style = EMOTION_STYLE.get(top_label, {"emoji": "🙂", "color": "#6C757D"})

        st.markdown(
            f"""
            <div class="result-card" style="background:{style['color']}22; border:2px solid {style['color']};">
                <div class="result-emoji">{style['emoji']}</div>
                <div class="result-label" style="color:{style['color']};">{top_label}</div>
                <div class="result-conf">{top_conf:.1%} confidence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Full probability breakdown**")
        df_probs = pd.DataFrame(ranked, columns=["emotion", "probability"]).set_index("emotion")
        st.bar_chart(df_probs, height=280)

        st.session_state.history.insert(0, {"comment": text, "emotion": top_label, "confidence": f"{top_conf:.1%}"})

    elif go:
        st.warning("Type a comment first.")

    if st.session_state.history:
        st.divider()
        st.markdown("**Session history**")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# Tab 2 — batch test, mirrors the notebook's "test with your own comments"
# ----------------------------------------------------------------------
with tab_batch:
    st.markdown(
        "Run the model against a batch of comments at once — paste your own, "
        "one per line, or start from the presets below."
    )

    default_block = "\n".join(SAMPLE_COMMENTS)
    batch_input = st.text_area("Comments (one per line)", value=default_block, height=200)

    if st.button("Run batch", type="primary", use_container_width=True):
        lines = [l.strip() for l in batch_input.splitlines() if l.strip()]
        rows = []
        for line in lines:
            ranked = predict(line, model, tokenizer, encoder, stop_words, lemmatizer, pad_sequences)
            label, conf = ranked[0]
            emoji = EMOTION_STYLE.get(label, {}).get("emoji", "")
            rows.append({"comment": line, "predicted emotion": f"{emoji} {label}", "confidence": f"{conf:.1%}"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# Sidebar — model card
# ----------------------------------------------------------------------
with st.sidebar:
    st.subheader("Model")
    st.markdown(
        """
        - **Architecture:** Embedding(10k, 128) → BiLSTM(64) → Dropout(0.5) → Dense(softmax)
        - **Classes:** 13 emotions
        - **Test accuracy:** 99.78%
        - **Max sequence length:** 100 tokens
        """
    )
    st.divider()
    st.markdown("**Legend**")
    for label, style in EMOTION_STYLE.items():
        st.markdown(f"{style['emoji']} {label}")
