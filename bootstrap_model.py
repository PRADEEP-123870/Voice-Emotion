"""Create a starter emotion model so the app can run without training data."""
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

os.makedirs("model", exist_ok=True)

labels = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
rng = np.random.default_rng(42)
X = rng.normal(size=(400, 40))
y = rng.choice(labels, size=400)

model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X, y)
joblib.dump(model, os.path.join("model", "emotion_model.pkl"))
print("Saved model/emotion_model.pkl")
