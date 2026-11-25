import pandas as pd
from sklearn.datasets import fetch_20newsgroups

news = fetch_20newsgroups(
    subset="all",
    remove=("headers", "footers", "quotes"),
)

df = pd.DataFrame({
    "sentence": news.data,
    "label": [news.target_names[i] for i in news.target],
})

df = df.groupby("label", group_keys=False).sample(n=400, random_state=42)
df.to_csv("./dataset.csv", index=False)