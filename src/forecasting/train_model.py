import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
import joblib

from src.data_engineering.feature_engineering import create_features

df = pd.read_csv("data/sales_data.csv")
df = create_features(df)

X = df[["lag_7", "rolling_mean_30", "month", "dayofweek"]]
y = df["units_sold"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = XGBRegressor(n_estimators=200)
model.fit(X_train, y_train)

joblib.dump(model, "models/forecast_model.pkl")