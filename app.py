from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    result = ""
    message = ""

    if request.method == "POST":

        message = request.form.get("message", "")

        if message.strip():

            message_vector = vectorizer.transform([message])
            prediction = model.predict(message_vector)

            if prediction[0] == 1:
                result = "SPAM MESSAGE"
            else:
                result = "NOT SPAM MESSAGE"

    return render_template(
        "index.html",
        result=result,
        message=message
    )


if __name__ == "__main__":
    app.run(debug=True)