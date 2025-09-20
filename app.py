import streamlit as st
import pickle
import re

# Load model and vectorizer
model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Clean text function
def clean_text(text):
    text = re.sub(r"<.*?>", "", text)  # remove HTML tags
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # remove non-letters
    return text.lower()

st.title("IMDB Sentiment Analysis App")

# Text input
user_input = st.text_area("Enter your movie review here:")

if st.button("Predict"):
    if user_input.strip():
        clean_review = clean_text(user_input)
        features = vectorizer.transform([clean_review])
        prediction = model.predict(features)[0]
        st.write("Prediction:", "Positive 😊" if prediction == 1 else "Negative 😡")
    else:
        st.warning("Please enter a review first.")
