# Atelier : Régression linéaire multiple



## Cas d'usage : conservation préventive (archives, bibliothèques, musées)

Maîtriser le microclimat des collections :  prédire le taux d'humidité relative dans une salle d'exposition ou une réserve en fonction de la température extérieure, du nombre de visiteurs présents dans la pièce (qui dégagent de la chaleur et de l'humidité) et d’autres facteurs.

*Présentation* : Regression_lineaire_Conservation.pptx


## Données

Le jeu de données contient 200 relevés horaires simulés pour une salle d'exposition sensible (ex. : fonds graphiques ou textiles), incluant :
- le nombre de visiteurs (nb_visiteurs), 
- la température extérieure (temp_exterieure_c), 
- l'humidité extérieure (humidite_exterieure_pct), 
- l'état du système de climatisation/déshumidification (cvc_actif : 0 ou 1) 
- et la variable cible à prédire : le taux d'humidité relative intérieure (humidite_relative_salle_pct)


## Code 

### 1. Exploration des données

Utiliser [JupyterLite](https://jupyter.org/try-jupyter/lab/) pour lancer les notebooks ou un environnement local.

*Notebook* : 1_Exploration_Multidimensionnelle_Humidite.ipynb

Le code produit :
- Vue d'ensemble univariée (grille de 6 graphiques) : Distributions de chaque capteur, équilibre des régimes du système CVC et proportion de relevés franchissant le seuil critique de 55 % HR.
- Matrice des relations croisées (Pairplot) : Visualisation simultanée de toutes les corrélations deux à deux en distinguant l'état du système CVC par couleur.
- Interactions 3D et 4D : Violin plots divisés croisant tranches d'affluence et état du CVC, accompagnés d'un graphique à bulles 4 dimensions (humidité extérieure, humidité salle, nombre de visiteurs et état CVC).
- Projection globale par analyse en composantes principales (ACP / Biplot) : Réduction des 5 variables numériques en 2 axes principaux pour visualiser la séparation spatiale entre les relevés « conformes » et « à risque » ainsi que l'orientation des vecteurs de variables.


 ![graphes](humidite.png "Vue d'ensemble des distributions") 


### 2. Régression linéaire
   
*Script Python* : prediction.py

*Notebook* : 2_Conservation_Preventive.ipynb

Le code couvre :
- l'entraînement d'une régression linéaire multiple 
- l'évaluation statistique (R^2, RMSE, MAE), 
- l'extraction des coefficients pour l'interprétabilité métier
- la prédiction d'un scénario (visite de 90 personnes)
- la génération de graphiques de diagnostic (valeurs réelles vs prédites et analyse des résidus)

```
=== MÉTRIQUES DE PERFORMANCE (JEU DE TEST) ===
R² (Variance expliquée)           : 0.866
RMSE (Erreur quadratique moyenne) : 1.84 % HR
MAE (Erreur absolue moyenne)      : 1.45 % HR
```

![humidité relative](reg_lin_multiple.jpg "Prédiction humidité relative") 



>Interprétation :
>
>- Lecture métier des coefficients : Le modèle permet de quantifier qu'un groupe de 100 visiteurs augmente l'humidité relative d'environ +8,5 %, tandis que l'activation du système CVC la réduit d'environ -4,5 %.
>- Aide à la décision (jauge critique) : Le seuil en pointillés à 55 % HR (norme courante pour les œuvres sur papier ou bois) montre comment transformer une prédiction continue en alerte opérationnelle (ex. : limiter la jauge de visiteurs les jours de forte pluie).
>- Limites de la linéarité : 
>   - inertie thermique des bâtiments anciens (nécessité d'introduire des variables décalées dans le temps / lag features comme l'humidité à \(t-1\)) 
>   - non-linéarité lorsque le système CVC sature.




