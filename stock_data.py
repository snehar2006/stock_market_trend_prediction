import yfinance as yf

# Download AAPL historical data
ticker = yf.Ticker("AAPL")
df = ticker.history(start="2015-01-01", end="2024-01-01")

# Reset index so Date becomes a column
df = df.reset_index()

# Keep only needed columns
df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

# Save to CSV
df.to_csv('AAPL.csv', index=False)
print("AAPL.csv saved successfully!")
print(df.head())