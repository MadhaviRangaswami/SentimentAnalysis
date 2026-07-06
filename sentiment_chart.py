import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("sentiment_data.csv")

data["Sentiment"].value_counts().plot(kind="bar")

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")

plt.show()