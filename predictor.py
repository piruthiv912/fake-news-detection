import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
import pickle

def clean_text(text):
    if not text:
        return ""
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    stop_words = set(stopwords.words('english'))
    stemmer = SnowballStemmer('english')
    
    words = nltk.word_tokenize(text)
    filtered_words = [stemmer.stem(word) for word in words if word not in stop_words]
    
    return " ".join(filtered_words)

class NewsPredictor:
    def __init__(self, model_path='models/best_model.pkl', vectorizer_path='models/tfidf_vectorizer.pkl'):
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            self.ready = True
        except Exception as e:
            print(f"Error loading models: {e}")
            self.ready = False

    def predict(self, text):
        if not self.ready:
            return None, 0.0

        cleaned_text = clean_text(text)
        vectorized_text = self.vectorizer.transform([cleaned_text])
        
        prediction = self.model.predict(vectorized_text)[0]
        
        # Get probability if the model supports it
        confidence = 0.0
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(vectorized_text)[0]
            confidence = max(probs)
        elif hasattr(self.model, "decision_function"):
            # Normalize decision function roughly, for SVC/PassiveAggressive
            dec = abs(self.model.decision_function(vectorized_text)[0])
            confidence = min(0.5 + (dec / 2.0), 0.99) # rough estimate
            
        return "Real News" if prediction == 1 else "Fake News", confidence

if __name__ == '__main__':
    predictor = NewsPredictor()
    result, conf = predictor.predict("Scientists confirm that the Earth is actually flat.")
    print(f"Prediction: {result} (Confidence: {conf:.2f})")
