# prepare_data.py
import pandas as pd
import numpy as np
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

nltk.download('vader_lexicon', quiet=True)
sia = SentimentIntensityAnalyzer()

def parse_enron_message(raw_message):
    if not isinstance(raw_message, str):
        return "", ""
    lines = raw_message.split('\n')
    subject = ""
    body_lines = []
    in_body = False
    for line in lines:
        if line.startswith("Subject:"):
            subject = line.replace("Subject:", "").strip()
        elif line.startswith("X-FileName:"):
            in_body = True
            continue
        elif in_body:
            body_lines.append(line)
    return subject, "\n".join(body_lines).strip()

def main():
    print("Reading raw Enron dataset...")
    # Kept at an agile 30,000 row subset for local performance optimization
    df = pd.read_csv("emails.csv", nrows=30000)
    
    print("Parsing headers...")
    parsed = df['message'].apply(parse_enron_message)
    df['subject'] = [p[0] for p in parsed]
    df['text'] = [p[1] for p in parsed]
    
    df = df.dropna(subset=['text'])
    df = df[df['text'].str.strip() != ""]
    
    print("Calculating statistical distributions...")
    df['char_count'] = df['text'].apply(len)
    df['neg_sentiment'] = df['text'].apply(lambda x: sia.polarity_scores(x)['neg'])
    df['excl_count'] = df['text'].apply(lambda x: x.count('!'))
    
    sentiment_cutoff = df['neg_sentiment'].quantile(0.85)
    short_cutoff = df['char_count'].quantile(0.15)
    
    def calculate_priority(row):
        if row['char_count'] <= short_cutoff or ("dollars" in row['text'].lower() and row['neg_sentiment'] == 0):
            return "Low"
        if row['neg_sentiment'] > sentiment_cutoff or row['excl_count'] > 2:
            return "High"
        return "Medium"
        
    df['priority'] = df.apply(calculate_priority, axis=1)
    
    print("\nNew Distribution Breakdown:")
    print(df['priority'].value_counts())
    
    df[['text', 'priority']].to_csv("processed_emails.csv", index=False)
    print("\nSaved output to 'processed_emails.csv'.")

if __name__ == "__main__":
    main()