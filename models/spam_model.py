import numpy as np
import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import nltk
from nltk.corpus import stopwords
import re

class SpamModel:
    def __init__(self):
        self.pipeline = None
        self.model_path = 'saved_models/spam_model.pkl'
        
        # Download NLTK data
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            print("Downloading NLTK stopwords...")
            nltk.download('stopwords', quiet=True)
    
    def load_or_train(self):
        """Load existing model or train a new one"""
        if os.path.exists(self.model_path):
            print("Loading existing Spam model...")
            self.pipeline = joblib.load(self.model_path)
            print("✓ Spam model loaded successfully!")
        else:
            print("Training new Spam model...")
            self.train()
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        # Convert to lowercase
        text = text.lower()
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text
    
    def train(self):
        """Train the spam detection model"""
        try:
            # Try to load from CSV
            if os.path.exists('datasets/spam.csv'):
                print("Loading spam data from CSV...")
                df = pd.read_csv('datasets/spam.csv', encoding='latin-1')
                
                # Common column names for spam datasets
                # Try different possible column names
                if 'v1' in df.columns and 'v2' in df.columns:
                    df = df[['v1', 'v2']]
                    df.columns = ['label', 'text']
                elif 'Category' in df.columns and 'Message' in df.columns:
                    df = df[['Category', 'Message']]
                    df.columns = ['label', 'text']
                elif 'label' in df.columns and 'text' in df.columns:
                    pass  # Already in correct format
                else:
                    # Assume first two columns
                    df = df.iloc[:, :2]
                    df.columns = ['label', 'text']
                
                # Convert labels to lowercase
                df['label'] = df['label'].str.lower()
                # Map ham/spam to binary
                df['label'] = df['label'].map({'ham': 'ham', 'spam': 'spam'})
                
                # Drop any NaN values
                df = df.dropna()
                
                print(f"Loaded {len(df)} messages")
                print(f"Spam: {sum(df['label'] == 'spam')}, Ham: {sum(df['label'] == 'ham')}")
                
            else:
                # Create sample data
                print("CSV not found. Creating sample data...")
                sample_data = {
                    'text': [
                        'Free entry in 2 a wkly comp to win FA Cup final tkts',
                        'Hey how are you doing today',
                        'WINNER!! As a valued customer you have been selected',
                        'Can we meet tomorrow for lunch',
                        'Congratulations! You have won a £1000 prize',
                        'Thanks for your message. Talk to you later',
                        'URGENT! You have won a 1 week FREE membership',
                        'I will call you later tonight',
                    ],
                    'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham']
                }
                df = pd.DataFrame(sample_data)
                print("⚠ Using sample data. Add spam.csv for better accuracy!")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                df['text'], df['label'], 
                test_size=0.2, 
                random_state=42,
                stratify=df['label']
            )
            
            # Create pipeline
            self.pipeline = Pipeline([
                ('tfidf', TfidfVectorizer(
                    max_features=3000,
                    stop_words='english',
                    ngram_range=(1, 2)
                )),
                ('classifier', MultinomialNB(alpha=0.1))
            ])
            
            # Train
            print("Training model...")
            self.pipeline.fit(X_train, y_train)
            
            # Evaluate
            accuracy = self.pipeline.score(X_test, y_test)
            print(f"✓ Model trained! Test accuracy: {accuracy:.4f}")
            
            # Save model
            joblib.dump(self.pipeline, self.model_path)
            print(f"✓ Model saved to {self.model_path}")
            
        except Exception as e:
            print(f"Error training spam model: {e}")
            raise
    
    def predict(self, text):
        """Predict if text is spam or ham"""
        try:
            # Preprocess
            text_clean = self.preprocess_text(text)
            
            # Predict
            prediction = self.pipeline.predict([text_clean])[0]
            probabilities = self.pipeline.predict_proba([text_clean])[0]
            
            # Get probability of predicted class
            if prediction == 'spam':
                probability = probabilities[1] * 100  # Spam probability
            else:
                probability = probabilities[0] * 100  # Ham probability
            
            return prediction, probability
        except Exception as e:
            print(f"Error in prediction: {e}")
            raise