import tkinter as tk
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("sentiment_data.csv")

X = data["Text"]
y = data["Sentiment"]

vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

model = LogisticRegression()
model.fit(X_vectorized, y)

def analyze_sentiment():
    text = text_entry.get()

    text_vector = vectorizer.transform([text])

    prediction = model.predict(text_vector)[0]

    if prediction == "Positive":
        result = "😊 Positive"
    elif prediction == "Negative":
        result = "😞 Negative"
    else:
        result = "😐 Neutral"

    result_label.config(text=result)

root = tk.Tk()
root.title("Sentiment Analysis")
root.geometry("500x350")

title = tk.Label(
    root,
    text="😊 Sentiment Analyzer",
    font=("Arial", 18, "bold")
)
title.pack(pady=10)

text_entry = tk.Entry(root, width=50)
text_entry.pack(pady=10)

analyze_btn = tk.Button(
    root,
    text="Analyze Sentiment",
    command=analyze_sentiment
)
analyze_btn.pack(pady=10)

result_label = tk.Label(
    root,
    text="Enter a sentence",
    font=("Arial", 14)
)
result_label.pack(pady=20)

root.mainloop()