import streamlit as st
import pickle

# Load model & vectorizer
model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Sentiment Analysis App")
st.write("Enter a review to predict sentiment")

user_input = st.text_area("Review:")

if st.button("Predict Sentiment"):
    if user_input.strip() != "":
        text_vector = vectorizer.transform([user_input])
        prediction = model.predict(text_vector)[0]
        st.write("**Prediction:**", prediction)
    else:
        st.warning("Please enter some text.")
