from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("models/forecast_model.pkl")

@app.get("/")
def home():
    return {"status": "IntelliChain AI Running"}

@app.post("/predict")
def predict(data: dict):

    features = np.array([
        data["lag_7"],
        data["rolling_mean_30"],
        data["month"],
        data["dayofweek"]
    ]).reshape(1, -1)

    prediction = model.predict(features)

    return {"forecast": float(prediction[0])}