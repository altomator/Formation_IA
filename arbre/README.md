## Atelier : arbre de décision


Source : [Plot the decision surface of decision trees trained on the iris dataset](https://scikit-learn.org/stable/auto_examples/tree/plot_iris_dtc.html) (scikit-learn.org)

*Notebook* : plot_iris_dtc.html

1. Dessiner les aires de décision sur des arbres entraînés sur 2 variables.

 ![Visualisation de l'arbre de décision](https://github.com/altomator/Formation_IA/blob/main/arbre/decisions.png)
 
> Interprétation : on voit que les variables longueur de pétale ou largeur de pétale permettent de prédire intégralement la classe n° 1 (setosa, rouge).

2. Calculer l'arbre de décision complet.

![Visualisation de l'arbre de décision](https://github.com/altomator/Formation_IA/blob/main/arbre/arbre.png)

> Interprétation : dans la première noeud du modèle, la variable x[2] (longueur de pétale) permet de prédire intégralement la classe n° 1 (setosa, cf. graphe)
 :
``` x[2] <= 2.45 ```
