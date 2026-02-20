from sklearn.cluster import KMeans
import pandas as pd

df = pd.read_csv("data/sales_data.csv")

region_summary = df.groupby("outlet_id")["units_sold"].agg([
    "mean", "std"
]).reset_index()

kmeans = KMeans(n_clusters=4)
region_summary["cluster"] = kmeans.fit_predict(
    region_summary[["mean", "std"]]
)

region_summary.to_csv("data/region_clusters.csv", index=False)