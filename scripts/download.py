import pandas as pd

# Direct link to the raw data
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
df = pd.read_csv(url)

# Quick look at failure distribution
print(df['Machine failure'].value_counts(normalize=True))