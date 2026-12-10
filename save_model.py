import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

data = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    names=["label", "message"],
    encoding="latin-1"
)

data = data.drop_duplicates()

data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})

X = data["message"]
y = data["label"]

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True,
    max_features=10000
)

X_vectorized = vectorizer.fit_transform(X)

model = MultinomialNB(alpha=0.1)
model.fit(X_vectorized, y)

joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Improved model saved successfully!")
print("Model file: spam_model.pkl")
print("Vectorizer file: vectorizer.pkl")