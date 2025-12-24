# Step 1: Import libraries
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

# Load IMDB word index
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

# Load pre-trained model
model = load_model('simple_rnn_imdb.h5')

# Helper function (optional)
def decode_review(encoded_review):
    return ''.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

# Preprocess user input
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

# Streamlit UI
st.title(" Analysis")
st.write("Enter a movie review to classify it as Positive or Negative")

user_input = st.text_area("Movie Review")

if st.button("Classify"):
    processed_input = preprocess_text(user_input)
    prediction = model.predict(processed_input)[0][0]
    sentiment = "Positive" if prediction > 0.5 else "Negative"

    st.success(f"Sentiment: {sentiment}")
    st.write(f"Prediction Score: {prediction:.4f}")
else:
    st.info("Please enter a movie review")
