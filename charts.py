import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             roc_curve)
import joblib
from data_loader import load_and_prepare

# Load data
df = load_and_prepare('AAPL.csv')

features = ['Open', 'High', 'Low', 'Close', 'Volume',
            'SMA_10', 'SMA_50', 'EMA_20', 'RSI', 'MACD', 'Signal']

X = df[features]
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False)

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Train all 4 models
models = {
    'Logistic\nRegression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision\nTree':       DecisionTreeClassifier(random_state=42),
    'Random\nForest':       RandomForestClassifier(n_estimators=100,
                                                    random_state=42, n_jobs=-1),
    'Gradient\nBoosting':   GradientBoostingClassifier(n_estimators=100,
                                                        random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred  = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    results[name] = {
        'Accuracy':  round(accuracy_score(y_test, y_pred) * 100, 2),
        'Precision': round(precision_score(y_test, y_pred) * 100, 2),
        'Recall':    round(recall_score(y_test, y_pred) * 100, 2),
        'F1-Score':  round(f1_score(y_test, y_pred) * 100, 2),
        'AUC-ROC':   round(roc_auc_score(y_test, y_proba), 3),
        'model':  model,
        'y_pred': y_pred,
        'y_proba':y_proba
    }
    print(f"✅ {name.replace(chr(10),' ')}: {results[name]['Accuracy']}%")

rf_model = results['Random\nForest']['model']
y_pred_rf = results['Random\nForest']['y_pred']

# Save model
joblib.dump(rf_model, 'rf_model.pkl')
joblib.dump(scaler,   'scaler.pkl')

# ── Figure 5.1: Actual vs Predicted ──
close_test = df['Close'].iloc[-len(y_test):].values
predicted_prices = close_test.copy()
for i in range(1, len(predicted_prices)):
    if y_pred_rf[i] == 1:
        predicted_prices[i] = predicted_prices[i-1] * 1.005
    else:
        predicted_prices[i] = predicted_prices[i-1] * 0.995

days = range(1, len(close_test) + 1)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(days, close_test,       label='Actual Price',
        color='#1f77b4', linewidth=2)
ax.plot(days, predicted_prices, label='Predicted Trend',
        color='#ff7f0e', linewidth=2, linestyle='--')
ax.fill_between(days, close_test, predicted_prices,
                alpha=0.1, color='gray')
ax.set_xlabel('Trading Days', fontsize=12)
ax.set_ylabel('Stock Price (USD)', fontsize=12)
ax.set_title('Actual vs Predicted Stock Price Trend – Random Forest',
             fontsize=12)
ax.legend(fontsize=11)
ax.grid(linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=150)
plt.show()
print("✅ Actual vs Predicted chart saved!")

# ── Figure 5.2: Model Comparison Bar Chart ──
model_names = list(results.keys())
x     = np.arange(len(model_names))
width = 0.25
acc = [results[m]['Accuracy']  for m in model_names]
pre = [results[m]['Precision'] for m in model_names]
rec = [results[m]['Recall']    for m in model_names]

fig, ax = plt.subplots(figsize=(10, 6))
b1 = ax.bar(x - width, acc, width, label='Accuracy',
            color='#1f77b4', edgecolor='white')
b2 = ax.bar(x,         pre, width, label='Precision',
            color='#ff7f0e', edgecolor='white')
b3 = ax.bar(x + width, rec, width, label='Recall',
            color='#2ca02c', edgecolor='white')
ax.set_ylabel('Score (%)', fontsize=12)
ax.set_title('Model Performance Comparison', fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=10)
ax.set_ylim(40, 105)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.5)
for bars in [b1, b2, b3]:
    for bar in bars:
        ax.annotate(f'{bar.get_height():.1f}',
                    xy=(bar.get_x() + bar.get_width()/2,
                        bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', fontsize=8)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()
print("✅ Model comparison chart saved!")

# ── Figure 5.3: Confusion Matrix ──
cm = confusion_matrix(y_test, y_pred_rf)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax,
            xticklabels=['Down Trend', 'Up Trend'],
            yticklabels=['Down Trend', 'Up Trend'],
            annot_kws={"size": 16, "weight": "bold"})
ax.set_xlabel('Predicted Label', fontsize=13)
ax.set_ylabel('Actual Label', fontsize=13)
ax.set_title('Confusion Matrix – Random Forest', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("✅ Confusion matrix saved!")

# ── Figure 5.4: ROC Curve ──
fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
for (name, vals), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, vals['y_proba'])
    ax.plot(fpr, tpr,
            label=f"{name.replace(chr(10),' ')} (AUC={vals['AUC-ROC']})",
            color=color, linewidth=2)
ax.plot([0,1],[0,1],'k--', label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves – All Models', fontsize=12)
ax.legend(loc='lower right', fontsize=9)
ax.grid(linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=150)
plt.show()
print("✅ ROC curve saved!")

print("\n✅ All 4 charts generated and saved!")