# Task 4: Sentiment Analysis and Visualization
# Prodigy InfoTech Internship

# Import libraries
import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Install required libraries (uncomment if running for the first time)
# import os
# os.system('pip install pandas textblob matplotlib seaborn')

# Load the dataset
try:
    df = pd.read_csv('twitter_training.csv', header=None, names=['ID', 'Topic', 'Sentiment', 'Text'])  # Updated column names
    print('Dataset loaded successfully!')
except FileNotFoundError:
    print("Error: 'twitter_training.csv' not found. Please ensure it is in the same folder.")
    exit()

# Initial data overview
print('Initial Data Preview:')
print(df.head())
print('Dataset Shape:', df.shape)

# Data Cleaning
# Remove duplicates and null texts
df = df.dropna(subset=['Text'])  # Changed to 'Text' column
df = df.drop_duplicates(subset=['Text'])

# Convert date column if present (no date column here, so skipping)
# If date exists in future dataset, add: df['date'] = pd.to_datetime(df['date'])

# Save cleaned data
df.to_csv('cleaned_sentiment_data.csv', index=False)
print('Cleaned Data Preview:')
print(df.head())

# Sentiment Analysis using TextBlob
def get_sentiment(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0:
        return 'Positive'
    elif polarity < 0:
        return 'Negative'
    else:
        return 'Neutral'

df['sentiment'] = df['Text'].apply(get_sentiment)  # Changed to 'Text' column
df['sentiment_score'] = df['Text'].apply(lambda x: TextBlob(x).sentiment.polarity)

print('Sentiment Distribution:')
print(df['sentiment'].value_counts())

# Sentiment Visualization
# Sentiment Distribution by Topic
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='Topic', hue='sentiment', palette='Set2')
plt.title('Sentiment Distribution by Topic')
plt.xlabel('Topic/Brand')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.savefig('sentiment_by_topic.png')
plt.show()
print('Insight: Analyze which topics have more positive/negative sentiment')

# Overall Sentiment Pie Chart
plt.figure(figsize=(8, 8))
sentiment_counts = df['sentiment'].value_counts()
plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', colors=['lightcoral', 'lightblue', 'lightgreen'])
plt.title('Overall Sentiment Distribution in Social Media Data')
plt.savefig('overall_sentiment_pie.png')
plt.show()
print('Insight: Public opinion leans [positive/negative/neutral] based on the pie chart.')

# Time-based Sentiment Trends (no date column here)
# If date exists in future, uncomment and adjust:
"""
if 'date' in df.columns:
    df['month'] = df['date'].dt.to_period('M')
    monthly_sentiment = df.groupby(['month', 'sentiment']).size().unstack(fill_value=0)
    monthly_sentiment.plot(kind='line', figsize=(12, 6))
    plt.title('Sentiment Trends Over Time')
    plt.xlabel('Month')
    plt.ylabel('Count')
    plt.legend(title='Sentiment')
    plt.savefig('sentiment_trends_time.png')
    plt.show()
    print('Insight: Sentiment shifted [e.g., more positive in recent months], indicating changing public attitudes.')
"""

# Sentiment Score Distribution Histogram
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='sentiment_score', bins=20, kde=True, color='skyblue')
plt.title('Distribution of Sentiment Scores')
plt.xlabel('Sentiment Score (-1 to 1)')
plt.ylabel('Frequency')
plt.savefig('sentiment_score_distribution.png')
plt.show()
print('Insight: The majority of sentiments are [neutral/positive], with [outliers] indicating strong opinions.')

# Conclusion
print('Task 4 completed with sentiment analysis on social media data. Key patterns include [e.g., positive sentiment towards Brand X, negative trends over time]. Generated files: cleaned_sentiment_data.csv, sentiment_by_topic.png, overall_sentiment_pie.png, sentiment_score_distribution.png. Submit with all files.')