from flask import Flask, render_template, jsonify
import pandas as pd

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/data')
def data():
    df = pd.read_csv("cancer_dashboard_data.csv")

    total = len(df)
    malignant = len(df[df['Actual'] == 1])
    benign = len(df[df['Actual'] == 0])
    correct = len(df[df['Actual'] == df['Predicted']])
    accuracy = round((correct / total) * 100, 2)

    return jsonify({
        "total": total,
        "malignant": malignant,
        "benign": benign,
        "accuracy": accuracy,
        "correct": correct,
        "wrong": total - correct
    })

if __name__ == "__main__":
    app.run(debug=True)