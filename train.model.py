import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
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
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("nb", MultinomialNB())
])
parameters = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
    "tfidf__sublinear_tf": [True, False],
    "nb__alpha": [0.1, 0.5, 1.0]
}
grid = GridSearchCV(
    pipeline,
    parameters,
    cv=5,
    scoring="f1",
    n_jobs=-1
)
grid.fit(X_train, y_train)
best_model = grid.best_estimator_
predictions = best_model.predict(X_test)
print("BEST SETTINGS:")
print(grid.best_params_)
print("\nIMPROVED MODEL ACCURACY:")
print(accuracy_score(y_test, predictions) * 100, "%")
print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Spam", "Spam"]
))