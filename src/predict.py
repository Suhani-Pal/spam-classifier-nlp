import os
import joblib
from src.preprocess import clean_text

def predict_email(email_text: str, artifacts_dir: str = "artifacts") -> dict:
    """Loads saved artifacts and predicts whether a given email text is Spam or Ham."""
    vec_path = os.path.join(artifacts_dir, "vectorizer.joblib")
    model_path = os.path.join(artifacts_dir, "model.joblib")

    vectorizer = joblib.load(vec_path)
    model = joblib.load(model_path)

    cleaned = clean_text(email_text)
    features = vectorizer.transform([cleaned])
    
    probs = model.predict_proba(features)[0]
    spam_prob = probs[1]
    
    label = "Spam" if spam_prob >= 0.60 else "Ham"
    
    return {
        "text": email_text,
        "prediction": label,
        "spam_probability": round(float(spam_prob), 4)
    }