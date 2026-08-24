import os
import urllib.request
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

from src.preprocess import clean_text
from src.predict import predict_email

def load_data():
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", "sms.tsv")
    
    if not os.path.exists(file_path):
        print("Downloading dataset...")
        headers = {'User-Agent': 'Mozilla/5.0'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as response, open(file_path, 'wb') as out_file:
            out_file.write(response.read())
    
    df = pd.read_csv(file_path, sep="\t", header=None, names=["label", "text"])
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    df["cleaned_text"] = df["text"].apply(clean_text)
    return df

def train_and_save():
    print("Loading and processing dataset...")
    df = load_data()
    
    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned_text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=0.1)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(vectorizer, os.path.join("artifacts", "vectorizer.joblib"))
    joblib.dump(model, os.path.join("artifacts", "model.joblib"))
    print("Artifacts saved in 'artifacts/' folder.")

if __name__ == "__main__":
    # Uncomment if you need to train again:
    # train_and_save()
    
    print("\n--- Spam Classifier Active ---")
    while True:
        user_input = input("\nEnter an email text (or type 'exit' to quit): ")
        if user_input.lower() == 'exit':
            break
        
        result = predict_email(user_input)
        print(f"Prediction : {result['prediction']}")
        print(f"Spam Prob  : {result['spam_probability'] * 100:.2f}%")