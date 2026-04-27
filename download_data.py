import yfinance as yf
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

ticker = "AAPL"
print(f"Downloading fresh {ticker} data...")

# Download
df = yf.download(ticker, start="2010-01-01", period="max", progress=False)  # Gets all available up to today

# Select columns
df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

# Clean: drop any bad rows, sort, remove duplicates
df.dropna(inplace=True)
df = df.sort_index()
df = df[~df.index.duplicated(keep='first')]

# Debug check
print("Is index monotonic increasing?", df.index.is_monotonic_increasing)
print("First date:", df.index[0])
print("Last date:", df.index[-1])
print("Total rows:", len(df))

if not df.index.is_monotonic_increasing:
    raise ValueError("Data not monotonic after cleaning!")

# Save clean CSV
df.reset_index(inplace=True)
df.to_csv("data/AAPL_daily.csv", index=False)

print(f"\nSaved perfect clean data: {len(df)} rows to data/AAPL_daily.csv")