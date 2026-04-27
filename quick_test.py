import pandas as pd

df = pd.read_csv("data/AAPL_daily.csv")
print("Columns in CSV:", df.columns.tolist())
print("\nFirst few rows:")
print(df.head())