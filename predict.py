import pandas as pd
import numpy as np
import joblib
from data_loader import load_and_prepare

def predict_stock(filepath='AAPL.csv', ticker='AAPL'):

    # Load model and scaler
    model  = joblib.load('rf_model.pkl')
    scaler = joblib.load('scaler.pkl')

    # Load latest data
    df = load_and_prepare(filepath)

    features = ['Open', 'High', 'Low', 'Close', 'Volume',
                'SMA_10', 'SMA_50', 'EMA_20', 'RSI', 'MACD', 'Signal']

    # Use last row for prediction
    latest       = df[features].iloc[-1:]
    latest_close = df['Close'].iloc[-1]
    latest_rsi   = df['RSI'].iloc[-1]
    latest_sma10 = df['SMA_10'].iloc[-1]
    latest_sma50 = df['SMA_50'].iloc[-1]
    latest_macd  = df['MACD'].iloc[-1]

    # Scale and predict
    latest_scaled = scaler.transform(latest)
    prediction    = model.predict(latest_scaled)[0]
    confidence    = model.predict_proba(latest_scaled)[0]

    print("=" * 54)
    print("    STOCK MARKET TREND PREDICTION SYSTEM")
    print("    Powered by Random Forest Classifier")
    print("=" * 54)
    print(f"\n  STOCK      : {ticker}")
    print(f"  LAST CLOSE : ${latest_close:.2f}")
    print(f"  SMA 10     : ${latest_sma10:.2f}  |  SMA 50: ${latest_sma50:.2f}")
    print(f"  RSI        : {latest_rsi:.1f}     |  MACD  : {latest_macd:+.2f}")
    print()
    print("-" * 54)

    if prediction == 1:
        print("  PREDICTION : ▲ UPWARD TREND EXPECTED")
        print(f"  CONFIDENCE : {confidence[1]*100:.1f}%")
        print("  SIGNAL     : BUY / HOLD")
    else:
        print("  PREDICTION : ▼ DOWNWARD TREND EXPECTED")
        print(f"  CONFIDENCE : {confidence[0]*100:.1f}%")
        print("  SIGNAL     : CAUTION / SELL")

    print("-" * 54)
    print("  NOTE: For educational purposes only.")
    print("=" * 54)

# Run prediction
predict_stock('AAPL.csv', 'AAPL')