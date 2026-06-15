# generate_prediction.py

import pandas as pd
import pickle

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Load dataset
df = pd.read_csv("data.csv")

# 🔥 SAME CLEANING AS TRAINING
df = df.drop(columns=['Unnamed: 32'])

if 'id' in df.columns:
    df = df.drop(columns=['id'])

df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

# Split
X = df.drop(columns=['diagnosis'])
y = df['diagnosis']

# Scale
X_scaled = scaler.transform(X)

# Predict
predictions = model.predict(X_scaled)

# Save output
output = X.copy()
output['Actual'] = y
output['Predicted'] = predictions

output.to_csv("cancer_predictions.csv", index=False)

print("✅ Predictions generated successfully!")