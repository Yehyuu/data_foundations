import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_excel("Online Retail.xlsx")

df = df[["CustomerID", "Quantity", "UnitPrice", "Country"]].dropna()

df["Tevreden"] = (df["Quantity"] > 10) & (df["UnitPrice"] < 50)
df["Tevreden"] = df["Tevreden"].astype(int)

print(df.head())

