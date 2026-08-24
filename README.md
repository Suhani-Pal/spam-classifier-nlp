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





🚀 How to Run This Project (For Evaluators & Mentors)
Follow these steps to run the project locally from scratch:

1. Clone the Repository

Bash
git clone [https://github.com/Suhani-Pal/spam-classifier-nlp.git](https://github.com/Suhani-Pal/spam-classifier-nlp.git)
cd spam-classifier-nlp



2. Set Up Virtual Environment
On Windows:

PowerShell
python -m venv venv
.\venv\Scripts\activate


On macOS / Linux:

Bash
python3 -m venv venv
source venv/bin/activate



3. Install Dependencies
Bash
pip install -r requirements.txt



4. Train Model & Generate Artifacts
Run app.py once to download the dataset, train the Naïve Bayes classifier, evaluate metrics, and save the model artifacts in the artifacts/ folder:

Bash
python app.py





5. Launch the Web Interface
Start the Streamlit application to test custom messages interactively:

Bash
streamlit run streamlit_app.py
The app will automatically open in your web browser at http://localhost:8501.








📊 Model Performance Metrics
Accuracy: 98%

Spam Precision: 98% (Optimized to minimize False Positives / flagging legitimate email as spam)

Spam Recall: 87%