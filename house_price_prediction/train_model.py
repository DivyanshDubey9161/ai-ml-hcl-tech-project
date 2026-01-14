import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("data/synthetic_real_estate_20_features.csv")

X = df.drop("price", axis=1)
y = df["price"]

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

pipeline.fit(X, y)

# Save model INSIDE backend folder
with open("backend/model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Model trained and saved to backend/model.pkl")

