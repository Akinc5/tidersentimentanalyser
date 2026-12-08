
import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Load trained model and TF-IDF vectorizer
model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Preprocessing
stop_words = set(stopwords.words("english"))
stop_words -= {"no", "not", "nor"}

lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)

    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)


# Streamlit configuration
st.set_page_config(
    page_title="Customer Sentiment Analyzer",
    page_icon="💬",
    layout="centered"
)

# Application heading
st.title("💬 Customer Sentiment Analyzer")

st.write(
    "Enter a customer review to predict its sentiment "
    "using Machine Learning."
)

st.divider()

# Review input
review = st.text_area(
    "Enter Customer Review",
    placeholder="Example: The product is amazing and works perfectly!",
    height=150
)

# Analyze button
if st.button("Analyze Sentiment", type="primary"):

    if review.strip():

        # Preprocess review
        cleaned_review = clean_text(review)

        # Convert text into TF-IDF features
        review_vector = tfidf.transform([cleaned_review])

        # Predict sentiment
        prediction = model.predict(review_vector)[0]

        # Get probabilities
        probabilities = model.predict_proba(review_vector)[0]

        classes = model.classes_

        # Get predicted class probability
        prediction_index = list(classes).index(prediction)
        confidence = probabilities[prediction_index] * 100

        # Sentiment colors
        colors = {
            "Positive": "green",
            "Negative": "red",
            "Neutral": "orange"
        }

        st.divider()

        # Prediction result
        st.subheader("Prediction")

        st.markdown(
            f"### :{colors.get(prediction, 'blue')}[{prediction}]"
        )

        # Confidence score
        st.subheader("Prediction Confidence")

        st.metric(
            label="Predicted Class Probability",
            value=f"{confidence:.2f}%"
        )

        # Confidence interpretation
        if confidence >= 80:
            st.success("High prediction confidence")

        elif confidence >= 60:
            st.warning("Moderate prediction confidence")

        else:
            st.error(
                "Low prediction confidence - "
                "the review may be ambiguous."
            )

        st.divider()

        # Probability distribution
        st.subheader("Probability Distribution")

        for sentiment, probability in zip(classes, probabilities):

            percentage = float(probability) * 100

            st.write(
                f"**{sentiment}: {percentage:.2f}%**"
            )

            st.progress(float(probability))

        st.divider()

        # Review summary
        st.subheader("Review Summary")

        st.write("**Original Review:**")
        st.info(review)

        st.write("**Processed Review:**")
        st.code(cleaned_review)

        st.success("Review analyzed successfully!")

        st.caption(
            "Note: Probabilities represent model estimates "
            "and may not be calibrated confidence scores."
        )

    else:
        st.warning("Please enter a review first.")

