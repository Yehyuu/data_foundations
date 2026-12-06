import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Stap 1: Dataset laden en verkennen
iris = load_iris(as_frame=True)
df = iris.frame
print(iris.target_names)

print("Head:")
print(df.head())
print("\n Describe:")
print(df.describe())
print("\n Correlation:")
print(df.corr())

# print with species just to see
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
print(df.groupby("species").mean())

# Correlation heatmap
sns.heatmap(df.drop(columns=["target", "species"]).corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.savefig("correlation.png", dpi=150, bbox_inches="tight")


# Gedachten correlatie zover:
# Petal length en width hebben een sterke correlatie van 0.96, ook met sepal length
# Bloemen met langer bloemblad hebben vaak bredere bloembladen en langer kelkblad

# Sepal width wijkt af en is negatief met petal length, petal width, en een klein beetje met sepal length
# Bloemen met langere petals hebben dus eerder smallere kelkbladen


# Stap 2: feature selectie en scaling

# Features en labels definieren
X = df[["petal width (cm)", "sepal width (cm)"]]
y = df["target"]

# Data splitsen
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaled rond 0 met spreiding 1
# - −1 betekent een standaardafwijking onder het gemiddelde.
# - 0 betekent precies gemiddeld.
# - +2 betekent twee standaardafwijkingen boven het gemiddelde.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Controleer de splitsing
print("\nTrainingsset:\n", X_train.head())
print("\nTestset:\n", X_test.head())
print("\n Feature scaling:")
print(pd.DataFrame(X_train_scaled, columns=X.columns).describe().loc[["mean", "std"]])

# Petal length en petal width correleren sterk met de doelvariabele (0,95 en 0,96) 
# maar ook onderling zeer sterk (0,96)


# Model bouwen

# trainnen
model = SVC(kernel="rbf", random_state=42)
model.fit(X_train_scaled, y_train)

# Voorspellingen maken
y_pred = model.predict(X_test_scaled)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Nauwkeurigheid: {accuracy:.2f}")

# Stap 4: Resultaten evalueren
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))


# Scatterplot petal length vs petal width
plt.figure()
sns.scatterplot(data=df, x="petal length (cm)", y="petal width (cm)", hue="species")
plt.title("Iris: petal length vs petal width per soort")
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.savefig("scatter.png", dpi=150, bbox_inches="tight")

# Stap 4: Analyseer de resultaten

feature_importances = permutation_importance(model, X_test_scaled, y_test, random_state=42).importances_mean
features = X.columns

plt.figure()
plt.barh(features, feature_importances, color="skyblue")
plt.xlabel("Belang van kenmerken")
plt.title("Kenmerkbelang (Feature Importance)")
plt.savefig("analysis.png", dpi=150, bbox_inches="tight")

# petal width is veruit het belangrijkste kenmerk voor de SVM, en sepal width draagt weinig bij. 