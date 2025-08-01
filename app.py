# app.py

import os
import json
import time
import pickle
import string
import streamlit as st
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import nltk
from streamlit_lottie import st_lottie
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Preprocessor function
ps = PorterStemmer()
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    text = [word for word in text if word.isalnum()]
    text = [word for word in text if word not in stopwords.words('english') and word not in string.punctuation]
    text = [ps.stem(word) for word in text]
    return ' '.join(text)

# Model training function
def train_model():
    df = pd.read_csv("spam.csv", encoding='latin-1')[['v1', 'v2']]
    df.columns = ['label', 'text']
    df['transformed_text'] = df['text'].apply(transform_text)

    X = df['transformed_text']
    y = df['label'].map({'ham': 0, 'spam': 1})

    # ✅ Correct: Use TfidfVectorizer (not TfidfTransformer)
    tfidf = TfidfVectorizer()
    X_vec = tfidf.fit_transform(X)

    model = MultinomialNB()
    model.fit(X_vec, y)

    # Save to pickle
    pickle.dump(tfidf, open('vectorizer.pkl', 'wb'))
    pickle.dump(model, open('model.pkl', 'wb'))

# Train if not already trained
if not os.path.exists("vectorizer.pkl") or not os.path.exists("model.pkl"):
    train_model()

# Load model and vectorizer
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# Load animation file
def load_lottiefile(filepath: str):
    with open(filepath, 'r') as f:
        return json.load(f)

# --- Streamlit App UI ---
st.image("logo.svg")
st.title("Identify spam messages with a click of a button")
st.markdown('Protect yourself from *getting spammed* by using this service.')

col1, col2, col3 = st.columns((1.5, 0.5, 1))
with col1:
    st.header("How it works")
    st.markdown("This application uses **Multinomial Naive Bayes** to classify messages into Spam or Not Spam.   "
                "*The **precision** of the result is 100% and the **accuracy** is 97.2%.*")
with col2:
    st.text("")
with col3:
    try:
        lottie_spam = load_lottiefile("side_image.json")
        st_lottie(lottie_spam, speed=0.5, loop=True, quality="high", height=250, width=250)
    except:
        st.warning("Animation file 'side_image.json' not found.")

st.header("Email/SMS Spam Classifier")
input_msg = st.text_area("Enter the message")

if st.button('Predict'):
    transformed_msg = transform_text(input_msg)
    vector_input = tfidf.transform([transformed_msg])
    result = model.predict(vector_input)[0]

    with st.spinner('Wait for it...'):
        time.sleep(1)
    if result == 1:
        st.error("🚨 This is a Spam message")
    else:
        st.success("✅ This is not a Spam Message")
