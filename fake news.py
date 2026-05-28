import nltk
import random
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import NaiveBayesClassifier
from nltk.classify.scikitlearn import SklearnClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

# Download necessary resources for NLTK
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Load the dataset (fake and real news)
# Replace this with your dataset
# Assume the dataset has two columns: 'text' and 'label' where 'text' contains the news text and 'label' contains the class (fake or real)
# Also assume the dataset is in a CSV file named 'news_dataset.csv'
"""import pandas as pd
news_df = pd.read_csv('news_dataset.csv')

# Preprocessing: Tokenization, Stopword Removal, Lemmatization
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    words = word_tokenize(text.lower())
    words = [lemmatizer.lemmatize(word) for word in words if word.isalpha() and word not in stop_words]
    return ' '.join(words)

news_df['processed_text'] = news_df['text'].apply(preprocess_text)

# Feature Extraction: Bag of Words (CountVectorizer)
vectorizer = CountVectorizer(max_features=1000)  # You can adjust max_features as needed
X = vectorizer.fit_transform(news_df['processed_text']).toarray()
y = news_df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the classifier (Naive Bayes)
naive_bayes_classifier = NaiveBayesClassifier.train(zip(X_train, y_train))

# Evaluate the classifier
accuracy = nltk.classify.accuracy(naive_bayes_classifier, zip(X_test, y_test))
print("Accuracy:", accuracy)"""
