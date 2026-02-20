import pandas as pd
import numpy as np

np.random.seed(42)

def generate_data():

    dates = pd.date_range(start="2021-01-01", end="2023-12-31")
    outlets = range(1, 2001)
    skus = range(1, 501)

    data = []

    for date in dates:
        for outlet in np.random.choice(outlets, 200):
            for sku in np.random.choice(skus, 50):

                base_demand = np.random.poisson(20)
                seasonal = 10 * np.sin(date.dayofyear / 365 * 2 * np.pi)
                demand = max(0, int(base_demand + seasonal))

                data.append([
                    date,
                    outlet,
                    sku,
                    demand,
                    demand * np.random.uniform(10, 100)
                ])

    df = pd.DataFrame(data, columns=[
        "date", "outlet_id", "sku_id", "units_sold", "revenue"
    ])

    df.to_csv("data/sales_data.csv", index=False)

if __name__ == "__main__":
    generate_data()