# train.py
import pandas as pd
import numpy as np
import re
import os
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.ensemble import VotingClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('vader_lexicon', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
sia = SentimentIntensityAnalyzer()

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    return " ".join([lemmatizer.lemmatize(w) for w in words if w not in stop_words])

def extract_custom_features(df, text_column):
    features = pd.DataFrame()
    sentiments = df[text_column].apply(lambda x: sia.polarity_scores(str(x)))
    features['compound'] = [s['compound'] for s in sentiments]
    features['pos'] = [s['pos'] for s in sentiments]
    features['neg'] = [s['neg'] for s in sentiments]
    
    features['char_count'] = df[text_column].apply(lambda x: len(str(x)))
    features['word_count'] = df[text_column].apply(lambda x: len(str(x).split()))
    features['exclamation_count'] = df[text_column].apply(lambda x: str(x).count('!'))
    return features

def main():
    # File targets for caching data vectors
    cache_train = "balanced_train_data.pkl"
    cache_test = "test_data.pkl"
    
    # CHECK IF JOBLIB CACHE EXISTS
    if os.path.exists(cache_train) and os.path.exists(cache_test):
        print("⚡ Joblib Cache Detected! Loading pre-computed matrix vectors instantly...")
        X_train_res, y_train_res = joblib.load(cache_train)
        X_test, y_test = joblib.load(cache_test)
    else:
        print("📂 No cache found. Re-building text metrics from scratch...")
        df = pd.read_csv("processed_emails.csv")
        
        label_mapping = {"Low": 0, "Medium": 1, "High": 2}
        df['label'] = df['priority'].map(label_mapping)
        
        print("Cleaning strings...")
        df['cleaned_text'] = df['text'].apply(clean_text)
        
        print("Vectorizing via TF-IDF (300 feature limit for speed)...")
        tfidf = TfidfVectorizer(max_features=300, stop_words='english')
        tfidf_matrix = tfidf.fit_transform(df['cleaned_text']).toarray()
        tfidf_df = pd.DataFrame(tfidf_matrix, columns=[f"tfidf_{i}" for i in range(tfidf_matrix.shape[1])])
        
        meta_df = extract_custom_features(df, 'text')
        X = pd.concat([tfidf_df, meta_df], axis=1)
        y = df['label'].values
        X.columns = X.columns.astype(str)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        print("Applying SMOTE over-sampling...")
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        
        # WRITE DATA MATRIX TO JOBLIB CACHE FOR NEXT RUN
        print("💾 Saving generated data matrices to joblib cache disk...")
        joblib.dump((X_train_res, y_train_res), cache_train)
        joblib.dump((X_test, y_test), cache_test)
        joblib.dump(tfidf, "tfidf_vectorizer.pkl")
        joblib.dump(X.columns.tolist(), "feature_columns.pkl")
        joblib.dump({0: "Low", 1: "Medium", 2: "High"}, "label_mapping.pkl")

    # Model training runs utilizing full thread scaling (n_jobs=-1)
    print("Training XGBoost + LightGBM Ensemble Classifiers...")
    xgb = XGBClassifier(n_estimators=50, max_depth=4, learning_rate=0.1, n_jobs=-1, tree_method='hist', random_state=42, eval_metric='mlogloss')
    lgbm = LGBMClassifier(n_estimators=50, max_depth=4, learning_rate=0.1, n_jobs=-1, verbose=-1, random_state=42)
    
    ensemble = VotingClassifier(estimators=[('xgb', xgb), ('lgbm', lgbm)], voting='soft')
    ensemble.fit(X_train_res, y_train_res)
    
    y_pred = ensemble.predict(X_test)
    print("\n--- Model Evaluation ---")
    print(classification_report(y_test, y_pred, target_names=["Low", "Medium", "High"]))
    
    print("Saving trained ensemble model...")
    joblib.dump(ensemble, "ensemble_model.pkl")
    print("Pipeline compilation complete!")

if __name__ == "__main__":
    main()