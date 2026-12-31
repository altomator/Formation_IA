import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import gaussian_kde

# Ajout de l'option manquante pour éviter l'erreur avec les anciennes versions de seaborn
pd._config.config.register_option("mode.use_inf_as_na", False)

# 1. Chargement des donnees
df = pd.read_csv("conservation_preventive_humidite.csv")

X = df[["nb_visiteurs", "temp_exterieure_c", "humidite_exterieure_pct", "cvc_actif"]]
y = df["humidite_relative_salle_pct"]

# 2. Séparation Entrainement / Test (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Entrainement du modèle de régression linéaire multiple
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Prédictions et métriques d'évaluation
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"--- Performance du modèle ---")
print(f"R2 (Coefficient de détermination) : {r2:.3f}")
print(f"RMSE (Erreur quadratique moyenne) : {rmse:.2f} % HR")
print(f"MAE (Erreur absolue moyenne)      : {mae:.2f} % HR\n")

# 5. Interprétabilité métier : Poids des variables
print("--- Equation et poids des facteurs ---")
print(f"Ordonnée à l'origine (Intercept) : {model.intercept_:.2f} %")
for feature, coef in zip(X.columns, model.coef_):
    print(f" {feature:25s} : {coef:+.4f}")

# 6. Datavisualisation pédagogique (3 graphiques)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Graphique A : Réel vs Prédit + Seuil critique de conservation (ex: 55% HR)
axes[0].scatter(y_test, y_pred, alpha=0.75, color="#1f77b4", edgecolors="k")
axes[0].plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=2, label="Prédiction parfaite")
axes[0].axhline(55, color="orange", linestyle=":", lw=1.5, label="Seuil d'alerte (55% HR)")
axes[0].axvline(55, color="orange", linestyle=":", lw=1.5)
axes[0].set_title("Valeurs Réelles vs Prédites")
axes[0].set_xlabel("Humidité relative Réelle (%)")
axes[0].set_ylabel("Humidité relative Prédite (%)")
axes[0].legend()

# Graphique B : Impact de l'affluence selon l'état du système CVC
sns.regplot(
    data=df[df["cvc_actif"] == 1], x="nb_visiteurs", y="humidite_relative_salle_pct",
    ax=axes[1], label="CVC Actif (1)", scatter_kws={"alpha": 0.4}, color="#2ca02c"
)
sns.regplot(
    data=df[df["cvc_actif"] == 0], x="nb_visiteurs", y="humidite_relative_salle_pct",
    ax=axes[1], label="CVC Arrété (0)", scatter_kws={"alpha": 0.4}, color="#d62728"
)
axes[1].axhline(55, color="orange", linestyle=":", lw=1.5)
axes[1].set_title("Impact des visiteurs et du CVC sur l'HR")
axes[1].set_xlabel("Nombre de visiteurs dans la salle")
axes[1].set_ylabel("Humidité relative (%)")
axes[1].legend()

# Graphique C : Distribution des résidus (vérification des hypothèses)
residus = y_test - y_pred
#residus_copie = np.array(residus, copy=True)
#sns.histplot(residus_copie, kde=True, ax=axes[2], color="#9467bd", bins=15)
#axes[2].axvline(0, color="r", linestyle="--", lw=1.5)
#axes[2].set_title("Distribution des résidus (Erreurs)")
#axes[2].set_xlabel("Erreur de prédiction (% HR)")
#axes[2].set_ylabel("Fréquence")

# Histogramme (en effectifs, comme seaborn par défaut)
counts, bin_edges, _ = axes[2].hist(
    residus, bins=15, color="#9467bd", alpha=0.6, edgecolor="black"
)

# Courbe de densité (KDE) mise à l'échelle des effectifs
kde = gaussian_kde(residus)
x_vals = np.linspace(min(residus), max(residus), 200)
bin_width = bin_edges[1] - bin_edges[0]
axes[2].plot(x_vals, kde(x_vals) * len(residus) * bin_width, color="#9467bd", linewidth=2)
axes[2].set_ylabel("Fréquence")
axes[2].set_xlabel("Erreur de prédiction (% HR)")
axes[2].set_title("Distribution des résidus (Erreurs)")


plt.tight_layout()
plt.show()
