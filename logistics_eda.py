import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv("data/logistics_shipments.csv")
df["pickup_datetime"]=pd.to_datetime(df["pickup_datetime"])
df["delivery_datetime"]=pd.to_datetime(df["delivery_datetime"])
df["transit_hours"]=(df["delivery_datetime"]-df["pickup_datetime"]).dt.total_seconds()/3600
df["transit_days"]=df["transit_hours"]/24
df["transport_cost_usd"]=df["transport_cost_usd"].fillna(df["transport_cost_usd"].median())
df=df.drop_duplicates("shipment_id").copy()
cols=["transit_hours","transport_cost_usd","distance_km","shipment_weight_kg","shipment_volume_units"]
print(df[cols].describe())
corr=df[cols].corr()
print(corr)
os.makedirs("visuals",exist_ok=True)

sns.histplot(df["transit_hours"],kde=True,bins=30,color="C0")
plt.title("Distribution of Transit Times"); plt.xlabel("Transit Time (hours)"); plt.ylabel("Frequency")
plt.tight_layout(); plt.savefig("visuals/transit_time_distribution.png",dpi=180); plt.close()

sns.boxplot(y=df["transport_cost_usd"])
plt.title("Distribution of Transportation Costs"); plt.ylabel("Cost (USD)")
plt.tight_layout(); plt.savefig("visuals/cost_distribution_boxplot.png",dpi=180); plt.close()

df["pickup_week"]=df["pickup_datetime"].dt.isocalendar().week.astype(int)
weekly=df.groupby("pickup_week")["shipment_volume_units"].sum()
plt.plot(weekly.index,weekly.values,marker="o")
plt.title("Weekly Shipment Volume Trend"); plt.xlabel("Week of Year"); plt.ylabel("Total Units Shipped")
plt.tight_layout(); plt.savefig("visuals/shipment_volume_trend.png",dpi=180); plt.close()

sns.scatterplot(data=df,x="distance_km",y="transport_cost_usd",alpha=.5)
sns.regplot(data=df,x="distance_km",y="transport_cost_usd",scatter=False,color="red")
plt.title("Transportation Cost vs. Distance"); plt.xlabel("Distance (km)"); plt.ylabel("Cost (USD)")
plt.tight_layout(); plt.savefig("visuals/cost_vs_distance_scatter.png",dpi=180); plt.close()

df.groupby("carrier")[["transit_hours","transport_cost_usd"]].mean().plot(kind="bar",figsize=(9,6))
plt.title("Average Transit Time and Cost by Carrier"); plt.tight_layout()
plt.savefig("visuals/carrier_performance_comparison.png",dpi=180); plt.close()

sns.heatmap(corr,annot=True,fmt=".2f",center=0,cmap="coolwarm")
plt.title("Correlation Matrix of Key Variables"); plt.tight_layout()
plt.savefig("visuals/correlation_heatmap.png",dpi=180); plt.close()

sns.boxplot(data=df,x="origin_city",y="transit_hours")
plt.title("Transit Time Distribution by Origin City"); plt.xticks(rotation=45)
plt.tight_layout(); plt.savefig("visuals/transit_time_by_region.png",dpi=180); plt.close()
print("EDA and visualization completed successfully.")
