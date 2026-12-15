import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

# age, workclass, fnlwgt, education, education-num, marital-status,
# occupation, relationship, race, sex, capital-gain, capital-loss,
# hours-per-week, native-country, class

# verkennen -> bekijke hoeveel mannen of vrouwen, welke groepen, leeftijdsgroepen etc
adult = fetch_openml(name="adult", version=2, as_frame=True)

print("Info dataframe:")
adult.frame.info()

df = adult.frame
print("\nHead:")
print(df.head())

print("\nDescribe:")
print(df.describe())

print("\nCorrelation:")
print(df.corr(numeric_only=True))

sns.countplot(data=df, x="sex")
plt.title("Aantal per geslacht")
plt.savefig("sex.png", dpi=150, bbox_inches="tight")
plt.close()

sns.histplot(data=df, x="age", hue="sex", bins=30, multiple="dodge")
plt.title("Leeftijdsverdeling per geslacht")
plt.savefig("age.png", dpi=150, bbox_inches="tight")

# Er zijn dubbel zoveel mannen als dat er vrouwen zijn
# Voor elke leeftijd zijn er meer mannen dan vrouwen

# De meeste personen zijn leeftijd is rond 35
