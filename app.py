
import streamlit as st
import pickle

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: #00ADB5;
    margin-top: -20px;
}

.subtitle {
    text-align: center;
    color: #EEEEEE;
    font-size: 18px;
    margin-bottom: 30px;
}

.stTextArea textarea {
    font-size: 18px;
    border-radius: 12px;
}

.result {
    font-size: 28px;
    text-align: center;
    font-weight: bold;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: gray;
    margin-top: 50px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------
# LOAD MODEL & VECTORIZER
# ---------------------------------

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.title("📌 About Project")

st.sidebar.info(
    """
    This AI project analyzes movie reviews
    and predicts whether the sentiment is:

    😊 Positive  
    😠 Negative

    Technologies Used:
    • Python  
    • NLP  
    • Scikit-learn  
    • Streamlit
    """
)

# ---------------------------------
# MAIN TITLE
# ---------------------------------

st.markdown(
    '<p class="title">🎬 AI Sentiment Analysis</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Analyze IMDb Movie Reviews Using Machine Learning</p>',
    unsafe_allow_html=True
)

# ---------------------------------
# EXAMPLE REVIEWS
# ---------------------------------

st.subheader("📝 Example Reviews")

st.code("This movie was absolutely amazing and fantastic!")

st.code("Worst movie I have ever watched.")

# ---------------------------------
# USER INPUT
# ---------------------------------

review = st.text_area(
    "Enter Your Movie Review",
    height=180,
    placeholder="Type your review here..."
)

# ---------------------------------
# BUTTON
# ---------------------------------

if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("⚠ Please enter some text.")
    else:

        # Convert text
        review_vector = vectorizer.transform([review])

        # Predict sentiment
        prediction = model.predict(review_vector)

        # Predict probability
        probability = model.predict_proba(review_vector)

        confidence = max(probability[0]) * 100

        # Word Count
        word_count = len(review.split())

        # Display Result
        st.subheader("📊 Prediction Result")

        if prediction[0] == "positive":
            st.success("😊 Positive Review")
            st.balloons()
        else:
            st.error("😠 Negative Review")

        # Confidence Score
        st.markdown(
            f"<div class='result'>Confidence Score: {confidence:.2f}%</div>",
            unsafe_allow_html=True
        )

        # Progress Bar
        st.progress(int(confidence))

        # Statistics
        st.write(f"📌 Word Count: {word_count}")

# ---------------------------------
# FOOTER
# ---------------------------------

st.markdown("---")

st.markdown(
    "<p class='footer'>Built with ❤️ using Python, NLP & Streamlit</p>",
    unsafe_allow_html=True
)
