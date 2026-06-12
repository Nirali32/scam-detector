import sqlite3
from datetime import datetime
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# ---------------- DATABASE INIT ----------------
conn = sqlite3.connect('history.db')
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS logs
             (message TEXT, prediction TEXT, risk REAL, time TEXT)''')
conn.commit()
conn.close()

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model/scam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

# ---------------- HOME ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""
    risk_score = ""

    if request.method == "POST":

        message = request.form["message"]

        message_vector = vectorizer.transform([message])

        prediction = model.predict(message_vector)[0]

        probability = model.predict_proba(message_vector)
        risk_score = round(max(probability[0]) * 100, 2)

        # SAVE TO DATABASE
        conn = sqlite3.connect('history.db')
        c = conn.cursor()

        c.execute("INSERT INTO logs VALUES (?, ?, ?, ?)",
                  (message, prediction, risk_score, str(datetime.now())))

        conn.commit()
        conn.close()

    return render_template(
        "index.html",
        prediction=prediction,
        risk_score=risk_score
    )

# ---------------- HISTORY ROUTE ----------------
@app.route("/history")
def history():
    conn = sqlite3.connect('history.db')
    c = conn.cursor()

    c.execute("SELECT * FROM logs ORDER BY time DESC")
    data = c.fetchall()

    conn.close()

    return render_template("history.html", data=data)

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)