import streamlit as st
from src.predict import predict_email

st.title("📧 Email Spam Detector")
st.write("Enter email content below to analyze whether it is Spam or Ham.")

email_input = st.text_area("Email Content:", placeholder="Type or paste email here...")

if st.button("Analyze Email"):
    if email_input.strip():
        result = predict_email(email_input)
        
        if result["prediction"] == "Spam":
            st.error(f"🚨 Prediction: SPAM (Confidence: {result['spam_probability']*100:.2f}%)")
        else:
            st.success(f"✅ Prediction: HAM / LEGITIMATE (Spam Probability: {result['spam_probability']*100:.2f}%)")
    else:
        st.warning("Please enter some text first.")