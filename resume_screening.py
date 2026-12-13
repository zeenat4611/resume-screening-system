import pandas as pd
import numpy as np  
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Download NLTK resources
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

# Load dataset
df = pd.read_csv('UpdatedResumeDataSet.csv')  # Make sure you have this dataset


# Check data
print(df.head())

# Text Preprocessing Function
def clean_text(text):
    text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
    text = re.sub(r'[^a-zA-Z]', ' ', text)  # Remove numbers/symbols
    text = text.lower()
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return " ".join(text)

# Apply text cleaning
df['cleaned_resume'] = df['Resume'].apply(clean_text)

# Encode categories (labels)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['Category_encoded'] = le.fit_transform(df['Category'])

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['cleaned_resume']).toarray()
y = df['Category_encoded']


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction & Evaluation
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

# Save model and vectorizer
joblib.dump(model, 'resume_classifier_model.pkl')
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
joblib.dump(le, 'label_encoder.pkl')

# Load model and vectorizer
model = joblib.load('resume_classifier_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')
le = joblib.load('label_encoder.pkl')

# Predict function
def predict_resume_category(text):
    clean = clean_text(text)
    vec = tfidf.transform([clean]).toarray()
    pred = model.predict(vec)
    return le.inverse_transform(pred)[0]

# Example usage
resume_text = """Experienced Python developer with skills in machine learning and data science projects."""
predicted_category = predict_resume_category(resume_text)
print("Predicted Category:", predicted_category)

