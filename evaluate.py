"""One-time check on eval.csv. Run: python evaluate.py"""
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

train, data = pd.read_csv("train.csv"), pd.read_csv("eval.csv")
overlap = data["text"].isin(train["text"]) | data["id"].isin(train["id"])
print(f"Rows: {len(data)}. Also in train.csv: {overlap.sum()} (excluded)")
data = data[~overlap].drop_duplicates("text")
model = joblib.load("job_category_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
predicted = model.predict(vectorizer.transform(data["text"]))
print(f"Evaluated rows: {len(data)}")
print(f"Accuracy: {accuracy_score(data['category'], predicted):.2%}")
print(classification_report(data["category"], predicted, zero_division=0))
