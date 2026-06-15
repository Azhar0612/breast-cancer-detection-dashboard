# train_model.py

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("data.csv")

print("Before cleaning:", df.shape)

# 🔥 REMOVE PROBLEM COLUMN
df = df.drop(columns=['Unnamed: 32'])

# Drop id column
df = df.drop(columns=['id'])

# Convert diagnosis
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

print("After cleaning:", df.shape)

# Split data
X = df.drop(columns=['diagnosis'])
y = df['diagnosis']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model trained successfully!")