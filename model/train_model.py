import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import pickle
import os

# Generate realistic synthetic dataset
np.random.seed(42)
n = 500

study_hours      = np.random.uniform(1, 10, n)
attendance       = np.random.uniform(50, 100, n)
prev_score       = np.random.uniform(40, 100, n)
sleep_hours      = np.random.uniform(4, 9, n)
assignments_done = np.random.uniform(0, 100, n)

# Score formula with realistic noise
score = (
    study_hours      * 4.5  +
    attendance       * 0.3  +
    prev_score       * 0.25 +
    sleep_hours      * 1.2  +
    assignments_done * 0.15 +
    np.random.normal(0, 3, n)
)
score = np.clip(score, 0, 100)

df = pd.DataFrame({
    "study_hours":      study_hours,
    "attendance":       attendance,
    "prev_score":       prev_score,
    "sleep_hours":      sleep_hours,
    "assignments_done": assignments_done,
    "score":            score
})

df.to_csv("model/student_data.csv", index=False)

# Train / test split
X = df.drop("score", axis=1)
y = df["score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
r2  = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"✅ Model trained!")
print(f"   R² Score : {r2:.4f}")
print(f"   MSE      : {mse:.4f}")
print(f"   RMSE     : {np.sqrt(mse):.4f}")

# Save model and scaler
os.makedirs("model", exist_ok=True)
with open("model/model.pkl",  "wb") as f: pickle.dump(model,  f)
with open("model/scaler.pkl", "wb") as f: pickle.dump(scaler, f)

print("   model.pkl and scaler.pkl saved ✓")