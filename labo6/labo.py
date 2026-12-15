import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

# fnlwgt is final weight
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

print("\nNull values")
print(df.isnull().sum())

print("\nDuplicates")
print(df.duplicated().sum())
# kan toevallig gelijk zijn als capital gains/loss 0 is?

sns.countplot(data=df, x="sex")
plt.title("Aantal per geslacht")
plt.savefig("sex_count.png", dpi=150, bbox_inches="tight")
plt.close()

sns.histplot(data=df, x="age", hue="sex", bins=30, multiple="layer")
plt.title("Leeftijdsverdeling per geslacht")
plt.savefig("age_per_sex.png", dpi=150, bbox_inches="tight")
plt.close()

# Er zijn dubbel zoveel mannen als dat er vrouwen zijn
# Voor elke leeftijd zijn er meer mannen dan vrouwen

# De meeste personen zijn leeftijd is rond 35

sns.countplot(data=df, y="race")
plt.title("Aantal per ras")
plt.savefig("race_count.png", dpi=150, bbox_inches="tight")
plt.close()

# De data bevat heel veel blanke mensen, weinig andere rassen.

sns.countplot(data=df, y="education")
plt.title("Aantal met education")
plt.savefig("education_count.png", dpi=150, bbox_inches="tight")
plt.close()

education_order = df.sort_values("education-num")["education"].unique()
sns.countplot(data=df, y="education", hue="sex", order=education_order)
plt.title("Opleiding per geslacht")
plt.savefig("education_per_sex.png", dpi=150, bbox_inches="tight")
plt.close()

# Meer mannen met education maar er zijn ook meer mannen in general
# dus dit geeft geen duidelijk beeld over welk geslacht welke opleiding heeft.


sns.countplot(data=df, y="native-country")
plt.title("Aantal native country")
plt.savefig("native-country_count.png", dpi=150, bbox_inches="tight")
plt.close()

sns.countplot(data=df, y="workclass")
plt.title("Aantal per workclass")
plt.savefig("workclass_count.png", dpi=150, bbox_inches="tight")
plt.close()

# De meerderheid werkt private

# Er is bias in geslacht, meer mannen dan vrouwen
# ook in ras is er bias. Er zijn vooral blanke personen, en weinig ander ras
# native_country is er ook bias. Het zijn bijna allemaal amerikanen, bijna geen andere landen

# following https://www.geeksforgeeks.org/data-analysis/exploratory-data-analysis-in-python/
# als guide

# Kernel density plot
numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns

plt.figure(figsize=(14, len(numerical_columns) * 3))
for idx, feature in enumerate(numerical_columns, 1):
    plt.subplot(len(numerical_columns), 2, idx)
    sns.histplot(df[feature], kde=True)
    plt.title(f"{feature} | Skewness: {round(df[feature].skew(), 2)}")
plt.tight_layout()
plt.savefig("kernel_density_plot.png")
plt.close()

# De grote meerderheid heeft capital gain/loss 0

# Pair plot for showing the distribution of the individual variables
sns.set_palette("Pastel1")
sns.pairplot(df)
plt.suptitle("Pair Plot")
plt.savefig("pair_plot.png")
plt.close()

# Correlation matrix
sns.heatmap(
    df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="Pastel2", linewidths=2
)
plt.title("Correlation Heatmap")
plt.savefig("correlation_plot.png")
plt.close()
# zogoed als geen linear correlatie

income_share = pd.crosstab(df["sex"], df["class"], normalize="index") * 100
ax = income_share.plot(kind="bar", stacked=True, color=["#9ecae1", "#3182bd"], rot=0)
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.1f%%", label_type="center")
plt.title("Inkomen per geslacht")
plt.xlabel("Geslacht")
plt.ylabel("Percentage (%)")
plt.legend(title="Inkomen", bbox_to_anchor=(1, 1))
plt.savefig("income_per_sex.png", dpi=150, bbox_inches="tight")
plt.close()

# Vrouwen verdienen minder dan mannen
# Mannen hebben 3 keer meer kans dan vrouwen om meer dan 50k te verdienen
# Ookal zijn er meer mannen dan vrouwen is het gemiddelde wel dat mannen meer verdienen
# We weten hieruit nog niet waarom mannen meer verdienen

income_share = (
    pd.crosstab(df["race"], df["class"], normalize="index").sort_values(">50K") * 100
)
ax = income_share.plot(kind="barh", stacked=True, color=["#9ecae1", "#3182bd"])
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.1f%%", label_type="center")
plt.title("Inkomen per ras")
plt.xlabel("Percentage (%)")
plt.ylabel("Ras")
plt.legend(title="Inkomen", bbox_to_anchor=(1, 1))
plt.savefig("income_per_race.png", dpi=150, bbox_inches="tight")
plt.close()

# Asian-Pac-Islander en White verdienen het vaakst meer dan 50k
# Black, Other en Amer-Indian-Eskimo zitten rond 12%, dus minder dan de helft zo vaak
# Other en Amer-Indian-Eskimo zijn zeer kleine groepen, die percentages zijn minder betrouwbaar
# We weten hieruit nog niet waarom, dit kan ook door opleiding of beroep komen
