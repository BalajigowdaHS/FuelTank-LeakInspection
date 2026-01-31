import pandas as pd

df = pd.read_parquet("outputs/predictions.parquet")

# Show top 20 highest-risk tanks
top = df.sort_values("risk_score", ascending=False).head(20)

print(top)

