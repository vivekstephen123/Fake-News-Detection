from flask import Flask, request, render_template
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("fake_news_detection_model.pkl")

# Vectorizer for text preprocessing
vectorizer = joblib.load("tfidf_vectorizer.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['text']
    preprocessed_text = preprocess_text(text)
    vectorized_text = vectorizer.transform([preprocessed_text])
    prediction = model.predict(vectorized_text)
    if prediction[0] == 1:
        result = "Fake News"
    else:
        result = "Real News"
    return render_template('index.html', prediction=result)

def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(text.lower())
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word.isalnum()]
    tokens = [word for word in tokens if not word in stop_words]
    return " ".join(tokens)

if __name__ == '__main__':
    app.run(debug=True)
