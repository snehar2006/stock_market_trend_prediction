import pandas as pd
import numpy as np

def load_and_prepare(filepath='AAPL.csv'):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip().str.title()
    
    df = df.iloc[:, :6]
    df.columns = ['Date','Open','High','Low','Close','Volume']
    
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date'])
    
    # Fix: convert to numeric
    for col in ['Open','High','Low','Close','Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()
    
    df = df.sort_values('Date').reset_index(drop=True)

    # Technical Indicators
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()

    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + gain/loss))

    ema12 = df['Close'].ewm(span=12).mean()
    ema26 = df['Close'].ewm(span=26).mean()
    df['MACD'] = ema12 - ema26
    df['Signal'] = df['MACD'].ewm(span=9).mean()

    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df = df.dropna()

    print(f"Final shape: {df.shape}")
    print(f"Up days (1): {sum(df['Target']==1)}, Down days (0): {sum(df['Target']==0)}")
    return df

if __name__ == "__main__":
    df = load_and_prepare('AAPL.csv')
    print(df.tail())
    print("\n✅ Data loaded successfully!")