# train_model.py
import pandas as pd
import pickle
from sklearn.svm import SVC
import os

# Ensure models folder exists
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("datasets/training.csv")

# Split features and labels
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

# Train model
svc = SVC(probability=True)
svc.fit(X, y)

# Save model
with open("models/svc.pkl", "wb") as f:
    pickle.dump(svc, f)

print("✅ Model trained and saved in models/svc.pkl")
