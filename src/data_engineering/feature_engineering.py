import pandas as pd

def create_features(df):

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    df["month"] = df["date"].dt.month
    df["dayofweek"] = df["date"].dt.dayofweek

    df["lag_7"] = df.groupby(["outlet_id", "sku_id"])["units_sold"].shift(7)
    df["rolling_mean_30"] = df.groupby(
        ["outlet_id", "sku_id"]
    )["units_sold"].transform(lambda x: x.rolling(30).mean())

    df = df.dropna()

    return df