import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
from data_loader import load_and_prepare

# Load and prepare data
df = load_and_prepare('AAPL.csv')

# Features and Target
features = ['Open', 'High', 'Low', 'Close', 'Volume',
            'SMA_10', 'SMA_50', 'EMA_20', 'RSI', 'MACD', 'Signal']

X = df[features]
y = df['Target']

print(f"\nFeatures shape: {X.shape}")

# Train-Test Split (80/20) - keep chronological order
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False)

# Feature Scaling
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Train all 4 models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree':       DecisionTreeClassifier(random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100,
                                                   random_state=42, n_jobs=-1),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100,
                                                       random_state=42)
}

print("\n--- Model Training Results ---")
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    acc    = accuracy_score(y_test, y_pred) * 100
    print(f"✅ {name}: {acc:.2f}%")

# Train best model - Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_s, y_train)

y_pred = rf_model.predict(X_test_s)
print(f"\nBest Model Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
print(classification_report(y_test, y_pred,
      target_names=['Down Trend', 'Up Trend']))

# Save model and scaler
joblib.dump(rf_model, 'rf_model.pkl')
joblib.dump(scaler,   'scaler.pkl')
print("\n✅ Model saved as rf_model.pkl")
print("✅ Scaler saved as scaler.pkl")