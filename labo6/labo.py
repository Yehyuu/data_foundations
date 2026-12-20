import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml


# Stap 1 - Verkennen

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
# missing values in workclass (2799), occupation (2809) en native-country (857), rest is volledig
# mensen tijdelijk zonder job? native country geen idee.
# Deze missing values kunnen we best niet weghalen.

print("\nDuplicates")
print(df.duplicated().sum())
# kan toevallig gelijk zijn als capital gains/loss 0 is?
# 52 van 48842 rijen, verwaarloosbaar

print("\nVerdeling target")
print(df["class"].value_counts(normalize=True))
# 76% verdient <=50K en 24% >50K, de klassen zijn niet in balans
# als een ML model altijd <=50K voorspelt, zonder iets te leren, heeft het al 76% accuracy
# 76% is dus de baseline: een model is pas goed als het daar duidelijk boven zit
# accuracy alleen zegt dus weinig, daarom ook precision en recall voor >50K bekijken
# (vindt het model de mensen met >50K effectief terug?)

# mogelijke bias: sex, race, native-country, age
# relationship (Husband/Wife) en marital-status bevatten indirect geslacht (proxy variabele)
# relationship bevat dus ook indirect sex

# Stap 2 - EDA

sns.countplot(data=df, x="sex")
plt.title("Aantal per geslacht")
plt.savefig("countplot_sex.png", dpi=150, bbox_inches="tight")
plt.close()

sns.histplot(data=df, x="age", hue="sex", bins=30, multiple="layer")
plt.title("Leeftijdsverdeling per geslacht")
plt.savefig("histplot_age_per_sex.png", dpi=150, bbox_inches="tight")
plt.close()

# Er zijn dubbel zoveel mannen als dat er vrouwen zijn
# Voor elke leeftijd zijn er meer mannen dan vrouwen

# De meeste personen zijn leeftijd is rond 35

sns.countplot(data=df, y="race")
plt.title("Aantal per ras")
plt.savefig("countplot_race.png", dpi=150, bbox_inches="tight")
plt.close()

# De data bevat heel veel blanke mensen, weinig andere rassen.

sns.countplot(data=df, y="education")
plt.title("Aantal met education")
plt.savefig("countplot_education.png", dpi=150, bbox_inches="tight")
plt.close()

education_order = df.sort_values("education-num")["education"].unique()
education_share = pd.crosstab(df["education"], df["sex"], normalize="columns").loc[education_order] * 100
education_share.plot(kind="barh")
plt.title("Opleiding per geslacht (% binnen elk geslacht)")
plt.xlabel("Percentage (%)")
plt.savefig("barplot_education_per_sex_pct.png", dpi=150, bbox_inches="tight")
plt.close()

# Meer mannen met education maar er zijn ook meer mannen in general
# dus dit geeft geen duidelijk beeld over welk geslacht welke opleiding heeft.
# als we dit normalizen hebben vrouwen gelijke educatie, dus als er evenveel vrouwen zouden zijn zou dit hoog waarschijnlijk gelijk zijn.
# enkel bij Prof-school en Doctorate zitten mannen duidelijk hoger (3.7% vs 1.5%)


sns.countplot(data=df, y="native-country")
plt.title("Aantal native country")
plt.savefig("countplot_native_country.png", dpi=150, bbox_inches="tight")
plt.close()

sns.countplot(data=df, y="workclass")
plt.title("Aantal per workclass")
plt.savefig("countplot_workclass.png", dpi=150, bbox_inches="tight")
plt.close()

# De meerderheid werkt private -> geen unfair bias maar wel minder accuracy?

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
plt.savefig("histplot_kde_numeric.png")
plt.close()

# De grote meerderheid heeft capital gain/loss 0

# Pair plot for showing the distribution of the individual variables
sns.set_palette("Pastel1")
sns.pairplot(df)
plt.suptitle("Pair Plot")
plt.savefig("pairplot_numeric.png")
plt.close()

# Correlation matrix
sns.heatmap(
    df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="Pastel2", linewidths=2
)
plt.title("Correlation Heatmap")
plt.savefig("heatmap_correlation.png")
plt.close()
# zogoed als geen linear correlatie

sns.countplot(data=df, x="class")
plt.title("Verdeling inkomen")
plt.savefig("countplot_income.png", dpi=150, bbox_inches="tight")
plt.close()
# 76% verdient <=50K en 24% >50K, de klassen zijn niet in balans

income_share = pd.crosstab(df["sex"], df["class"], normalize="index") * 100
ax = income_share.plot(kind="bar", stacked=True, color=["#9ecae1", "#3182bd"], rot=0)
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.1f%%", label_type="center")
plt.title("Inkomen per geslacht")
plt.xlabel("Geslacht")
plt.ylabel("Percentage (%)")
plt.legend(title="Inkomen", bbox_to_anchor=(1, 1))
plt.savefig("stacked_bar_income_per_sex_pct.png", dpi=150, bbox_inches="tight")
plt.close()

# Vrouwen verdienen minder dan mannen
# Mannen hebben 3 keer meer kans dan vrouwen om meer dan 50k te verdienen
# Ookal zijn er meer mannen dan vrouwen is het gemiddelde wel dat mannen meer verdienen
# We weten hieruit nog niet waarom mannen meer verdienen
# Education is in percentages ongeveer gelijk tussen mannen en vrouwen (zie education per sex)
# education verklaart het verschil in inkomen dus niet, het moet uit iets anders komen
# zoals beroep, uren per week of discriminatie


# Stap 3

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
plt.savefig("stacked_bar_income_per_race_pct.png", dpi=150, bbox_inches="tight")
plt.close()

# Asian-Pac-Islander en White verdienen het vaakst meer dan 50k
# Black, Other en Amer-Indian-Eskimo zitten rond 12%, dus minder dan de helft zo vaak
# Other, black, Asian-Pac-Islander en Amer-Indian-Eskimo zijn zeer kleine groepen, die percentages zijn minder betrouwbaar
# We weten hieruit nog niet waarom, dit kan ook door opleiding of beroep komen
# Dit kan dus bias veroorzaken en oneerlijkheid.

sns.boxplot(data=df, x="sex", y="hours-per-week", hue="class")
plt.title("Uren per week per geslacht en inkomen")
plt.savefig("boxplot_hours_per_sex.png", dpi=150, bbox_inches="tight")
plt.close()
