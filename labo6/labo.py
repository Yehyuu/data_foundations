import pandas as pd
import hashlib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# Stap 1 - Verkennen

# fnlwgt is final weight
# age, workclass, fnlwgt, education, education-num, marital-status,
# occupation, relationship, race, sex, capital-gain, capital-loss,
# hours-per-week, native-country, class

# verkennen -> bekijke hoeveel mannen of vrouwen, welke groepen, leeftijdsgroepen etc
adult = fetch_openml(name="adult", version=2, as_frame=True)

print("Info dataframe:")
adult.frame.info() # type:ignore

df: pd.DataFrame = adult.frame # type:ignore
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
    sns.histplot(df[feature], kde=True)  # pyright: ignore[reportArgumentType]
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

# Vrouwen die over 50k verdienen werken iets minder dan mannen (41 uur < 46 uur) die meer 50k verdienen.
# Dit verklaart een klein deel waarom mannen meer verdienen dan vrouwen.
# wel is dit maar een klein deel en komt de grotere gap van ergens anders.

# Stap 4

# Fill lege values met unknown
# kolommen zijn van type category, "Unknown" moet eerst als nieuwe categorie toegevoegd worden
for col in ["workclass", "occupation", "native-country"]:
    df[col] = df[col].cat.add_categories("Unknown").fillna("Unknown")

print(df["class"].unique())

# Wat te voorspellen
y = (df["class"] == ">50K").astype(int)
# Welke data te gebruiken
X = df.drop(columns=["class", "fnlwgt"])

print(X.shape)
X = pd.get_dummies(X)
print(X.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# stratify=y: train en test krijgen allebei dezelfde 76/24 verdeling van inkomen

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Controleer de splitsing
print("\nTrainingsset:\n", X_train.head())  # pyright: ignore[reportAttributeAccessIssue]
print("\nTestset:\n", X_test.head())  # pyright: ignore[reportAttributeAccessIssue]
print("\n Feature scaling:")
print(pd.DataFrame(X_train_scaled, columns=X.columns).describe().loc[["mean", "std"]])


# Model

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n Nauwkeurigheid: {accuracy:.2f}")

print(classification_report(y_test, y_pred))
# 0 = <=50K, 1 = >50K
# precision: van alle mensen die het model als >50K voorspelt, hoeveel zijn dat echt?
#   -> hoe betrouwbaar is een gok van het model
# hoe vaak is het juist?
# recall: van alle mensen die echt >50K verdienen, hoeveel heeft het model gevonden?
#   -> hoeveel mist het model
# hoeveel echte >50k heef thet gevonden.
# f1-score: combinatie van precision en recall, is enkel hoog als beide hoog zijn
# support: hoeveel mensen van die klasse in de testset zitten
#
# simpel met 100 mensen: 76 verdienen echt <=50K, 24 echt >50K
# recall (kijkt naar de werkelijkheid):
#   van de 24 echte >50K vindt het model er 14 = 60%, 10 gemist
# precision (kijkt naar de gokken):
#   het model zegt 19 keer ">50K", 14 daarvan kloppen = 74%

# had moeite met dit te begrijpen dus dit voorbeeld helpt me precision en recall te begrijpen

# Het model doet dus goed bij het voorspellen voor <50k omdat hiervoor meer data was
# >50k is het zwakke punt. Recall is enkel 0.60%, dus uit 10 high earners heeft het 4 keer fout.
# Accuracy lijkt dus beter dan het is als we rekening houden met bias. Als er meer high earners waren in de testdata zal het waarschijnlijk een lagere accuracy hebben.
# Als de testdata bijvoorbeeld een grotere mix van rassen had, zou de accuracy ook hard kunnen veranderen
# Dit kan ook zo zijn voor andere eigenschappen zoals sex, native_country

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["<=50K", ">50K"], cmap="Blues")
plt.title("Confusion matrix")
plt.xlabel("Voorspeld")
plt.ylabel("Echt")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# 6945 juiste voorspellingen voor <=50k en 486 dat het model fout heeft voorspelt als >=50k
# 1400 juiste voorspellingen voor >=50k en 938 dat het model fout heeft voorspelt als <=50k

# Stap 5 - Bias in het model

# X_test heeft nog dezelfde index als df, zo vinden we het geslacht en ras van elke testpersoon terug
for col in ["sex", "race"]:
    group_test = df.loc[X_test.index, col]
    for group in group_test.unique():
        mask = (group_test == group).values
        print(f"\n{col} = {group} (n={mask.sum()})")
        print(classification_report(y_test[mask], y_pred[mask], zero_division=0))


# Overall doet het meer foute voorspellingen bij >50k
# Precision is voor iedereen ongeveer 0.75, als het model >50k zegt is het dus even betrouwbaar voor elke groep
# Maar de recall verschilt: bij vrouwen vindt het 53% van de high earners, bij mannen 61%
# Bij Black is dat maar 48%, het model mist dus ongeveer de helft van de Black high earners
# dit cijfer kunnen we redelijk vertrouwen: er zijn 129 Black high earners in de testset, 1 persoon verandert de recall maar ~1%
# (bij Other zijn er maar 10, daar verandert 1 persoon de recall al 10%)
# het resultaat is dus echt en geen toeval, alleen is het slecht nieuws voor het model
# slecht nieuws omdat het model dus oneerlijk is: Black high earners worden vaker als <50k gezien dan White (48% vs 61% gevonden)
# als bv. een bank dit model gebruikt, krijgen zij misschien geen lening terwijl ze genoeg verdienen
# Vrouwen en Black verdienen in de trainingsdata minder vaak >50k, dus het model gokt bij hen sneller <50k
# Other en Amer-Indian-Eskimo zijn moeilijk te vertrouwen sinds er zo kleine groepen zijn (10 en 13 high earners)
# Bij <50k is hun recall heel hoog (97% en 100%), toch betekent dit niet dat het model goed kan voorspellen,
# de trainingsdata bevat zo weinig van deze groep dat 1 persoon meer of minder de cijfers al hard verandert


# Stap 6 - fairness-metrics

sex_test = df.loc[X_test.index, "sex"]
y_pred_s = pd.Series(y_pred, index=X_test.index)   # turn it into a Series so groupby works

dp = y_pred_s.groupby(sex_test).mean()                       # demographic parity
eo = y_pred_s[y_test == 1].groupby(sex_test[y_test == 1]).mean()   # equal opportunity (TPR)

fairness = pd.DataFrame({"Demographic parity": dp, "Equal opportunity": eo})
print("\nFairness-metrics per geslacht:")
print(fairness.round(3))
print("Demographic parity ratio (vrouw/man):", round(dp["Female"] / dp["Male"], 3))

fairness.plot(kind="bar", rot=0)
plt.title("Fairness-metrics per geslacht")
plt.ylabel("Aandeel voorspeld >50K")
plt.savefig("barplot_fairness_per_sex.png", dpi=150, bbox_inches="tight")
plt.close()

# Bij demographic parity is het model duidelijk oneerlijk: 
# het voorspelt >50k bij 25% van de mannen, maar maar bij 8% van de vrouwen. 
# Bij equal opportunity is het verschil kleiner, 61% tegenover 53%, 
# maar het model vindt vrouwelijke high earners nog steeds minder vaak. 
# Het verschil bij demographic parity komt deels doordat mannen in de data echt vaker meer verdienen, 
# maar het model maakt dat verschil nog groter."
# tegenoverde echte nummers, 31% en 11% gokt het model 25% en 8%.
# in general gokt het sowieso meer naar onder 50k, maar voor vrouwen is dit een grotere drop dan bij mannen.

# Stap 7 - Anonimisatie

anon = df.copy()
# leeftijd in groepen, 39 en 44 worden allebei "36-45"
anon["age"] = pd.cut(anon["age"], bins=[0, 25, 35, 45, 55, 65, 120],
                     labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"])
# generieke labels voor geslacht en ras
anon["sex"] = anon["sex"].map({"Male": "M", "Female": "V"})
races = sorted(anon["race"].unique())
anon["race"] = anon["race"].map({r: f"Group {chr(65 + i)}" for i, r in enumerate(races)})  # Group A, B, C...
# hashing van land, zelfde land = zelfde code
anon["native-country"] = anon["native-country"].astype(str).map(lambda c: hashlib.sha256(c.encode()).hexdigest()[:8])

print("\nGeanonimiseerde data:")
print(anon[["age", "sex", "race", "native-country"]].head())

# zelfde model als stap 4, met dezelfde train/test rijen zodat we eerlijk kunnen vergelijken
X_anon = pd.get_dummies(anon.drop(columns=["class", "fnlwgt"]))
X_train_a, X_test_a = X_anon.loc[X_train.index], X_anon.loc[X_test.index]
scaler_a = StandardScaler()
model_a = LogisticRegression(max_iter=1000)
model_a.fit(scaler_a.fit_transform(X_train_a), y_train)
y_pred_a = model_a.predict(scaler_a.transform(X_test_a))

print(f"\nNauwkeurigheid geanonimiseerd: {accuracy_score(y_test, y_pred_a):.2f}")
print(classification_report(y_test, y_pred_a))

# fairness opnieuw berekenen, nu met M/V
sex_test_a = anon.loc[X_test.index, "sex"]
y_pred_a_s = pd.Series(y_pred_a, index=X_test.index)
dp_a = y_pred_a_s.groupby(sex_test_a).mean()
eo_a = y_pred_a_s[y_test == 1].groupby(sex_test_a[y_test == 1]).mean()
print("\nFairness-metrics geanonimiseerd:")
print(pd.DataFrame({"Demographic parity": dp_a, "Equal opportunity": eo_a}).round(3))


# Ik snap het punt niet van sex te anonimiseren naar M/V sinds dit geen effect heeft toch? het blijft man of vrouw
#
# Balans privacy vs bruikbaarheid:
# - M/V, Group A/B en hashing: alle bruikbaarheid blijft, maar bijna geen privacy, makkelijk terug te traceren
#   (hash van land is terug te rekenen want er zijn maar ~40 landen)
# - leeftijdsgroepen: wel een beetje echte privacy en kost bijna geen bruikbaarheid (accuracy zelfs 0.85 -> 0.86)
# - sex helemaal weglaten geeft meer privacy, maar dan kan je de fairness niet meer meten
# Meer privacy betekent dus minder bruikbaarheid, je moet kiezen wat belangrijker is of ervoor zorgen dat het niet tracable is, al weet ik niet hoe je dit doet.
