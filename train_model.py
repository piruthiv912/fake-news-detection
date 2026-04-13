import pandas as pd
import numpy as np
import string
import nltk
import pickle
import json
import os
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def clean_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    stop_words = set(stopwords.words('english'))
    stemmer = SnowballStemmer('english')
    
    words = nltk.word_tokenize(text)
    filtered_words = [stemmer.stem(word) for word in words if word not in stop_words]
    
    return " ".join(filtered_words)

def main():
    print("Loading datasets...")
    try:
        df = pd.read_csv('data/news.csv')
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    print("Dropping NaNs...")
    df.dropna(inplace=True)

    print("Combining Title and Text...")
    df['combined_text'] = df['title'] + " " + df['text']

    print("Cleaning text (this might take a minute)...")
    # Apply text cleaning
    df['clean_text'] = df['combined_text'].apply(clean_text)

    X = df['clean_text']
    y = df['label']

    print("Applying TF-IDF Vectorization...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_vectorized = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Naive Bayes': MultinomialNB(),
        'Passive Aggressive': PassiveAggressiveClassifier(max_iter=50)
    }

    results = {}
    best_model = None
    best_accuracy = 0
    best_model_name = ""

    os.makedirs('models', exist_ok=True)
    os.makedirs('metrics', exist_ok=True)

    print("Training Models...")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {
            'Accuracy': float(acc),
            'Precision': float(prec),
            'Recall': float(rec),
            'F1_Score': float(f1)
        }
        
        print(f"{name} - Accuracy: {acc:.4f}, Precision: {prec:.4f}")
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_model_name = name

    print(f"\nBest Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")
    
    print("Saving Models and Metrics...")
    with open('models/best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
        
    with open('models/tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)

    # Save metrics
    best_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_pred)
    cm_list = cm.tolist()
    results['confusion_matrix'] = cm_list
    with open('metrics/model_metrics.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("Training Complete! Models and metrics saved.")

if __name__ == '__main__':
    import ssl
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
        
    # Ensure NLTK data is downloaded
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
        
    main()
