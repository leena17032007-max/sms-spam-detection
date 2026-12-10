import pandas as pd

from sklearn.model_selection import train_test_split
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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train)

model = MultinomialNB()
model.fit(X_train, y_train)

print("Email Spam Detection System")
print("---------------------------")

message = input("Enter your message: ")

message_vector = vectorizer.transform([message])

prediction = model.predict(message_vector)

if prediction[0] == 1:
    print("Result: SPAM MESSAGE")
else:
    print("Result: NOT SPAM MESSAGE")