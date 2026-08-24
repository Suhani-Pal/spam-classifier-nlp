\# 📧 End-to-End NLP Spam Classification Engine



An NLP-powered email spam detection application built using Scikit-Learn, TF-IDF Vectorization, Multinomial Naïve Bayes, and Streamlit.



\---



\## 🛠️ Project Architecture



```text

spam-classifier-nlp/

│

├── data/

│   └── sms.tsv                  # Raw dataset

├── artifacts/

│   ├── vectorizer.joblib        # Saved TF-IDF Vectorizer

│   └── model.joblib             # Saved Naive Bayes Model

├── src/

│   ├── \_\_init\_\_.py

│   ├── preprocess.py            # Data cleaning utilities

│   └── predict.py               # Inference pipeline logic

├── app.py                       # Main training and evaluation script

├── streamlit\_app.py             # Streamlit Web UI application

├── requirements.txt             # Project dependencies

└── README.md                    # Project documentation

