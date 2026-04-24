import os
import string
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction import text as sklearn_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from warnings import filterwarnings

from sklearn.pipeline import Pipeline
filterwarnings("ignore")

df = pd.read_csv("data/amazon.csv")
print("\nDataset shape:", df.shape)
print("Dataset head:\n", df.head())

df = df[df['Positive'] != -1].copy()
df['label'] = df['Positive'].map({1: "Positive", 0: "Negative"})
df = df.drop(columns=['Positive'])

print("\nColumns in the dataset:", df.columns.tolist())
print("\nClass distribution:\n", df['label'].value_counts())

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    stop_words = set(sklearn_text.ENGLISH_STOP_WORDS)

def preprocess(text):
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

df['cleaned_review'] = df['reviewText'].apply(preprocess)

print("\nSample original review:\n", df['reviewText'].iloc[0])
print("\nSample cleaned review:\n", df['cleaned_review'].iloc[0])

X = df['cleaned_review']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ('vectorizer', TfidfVectorizer(
        sublinear_tf=True,
        max_features=3000,
        ngram_range=(1, 2),
        stop_words='english',

    )),
    ('model', MultinomialNB())
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

os.makedirs("model", exist_ok=True)
joblib.dump(pipeline, "model/sentiment_pipeline.pkl")
print("\nSaved trained pipeline to model/sentiment_pipeline.pkl")
