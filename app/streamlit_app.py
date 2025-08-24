import streamlit as st
import joblib
from pathlib import Path

MODEL_PATH = Path("models/spam_model.joblib")

st.set_page_config(page_title="SPAM SENTRY", page_icon="📩", layout="centered")

st.title("📩 SPAM SENTRY")
st.write("A machine learning app to detect spam messages.")

# Load model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Input box
user_input = st.text_area("Enter a message to check:")

if st.button("Check"):
    if user_input.strip():
        prediction = model.predict([user_input])[0]
        label = "🚨 SPAM" if prediction == 1 or prediction == "spam" else "✅ HAM"
        st.subheader(f"Prediction: {label}")
    else:
        st.warning("Please type a message first.")
