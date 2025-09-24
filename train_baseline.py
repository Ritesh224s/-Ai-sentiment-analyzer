# train_baseline.py
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

df = pd.read_csv("reply_classification_dataset.csv")
text_col = "reply"
label_col = "label"

def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s)
    s = re.sub(r'http\S+|www\.\S+', ' ', s)
    s = re.sub(r'\S+@\S+', ' ', s)
    s = s.lower()
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

df["__text__"] = df[text_col].apply(clean_text)
df["__label__"] = df[label_col].astype(str).str.lower().map({
    "pos":"positive","positive":"positive","interested":"positive",
    "neg":"negative","negative":"negative","not interested":"negative",
    "neutral":"neutral"
}).fillna(df[label_col].astype(str).str.lower())

df = df[df["__text__"].str.strip() != ""]
df = df[df["__label__"].isin(["positive","neutral","negative"])]

X = df["__text__"].values
y = df["__label__"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=20000)),
    ("clf", LogisticRegression(max_iter=1000))
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1-macro:", f1_score(y_test, y_pred, average="macro"))
print(classification_report(y_test, y_pred))

joblib.dump(pipeline, "svaraai_pipeline.joblib")




