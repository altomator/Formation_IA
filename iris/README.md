# Atelier : matrice de confusion 

Outils : Scikit, matplotlib

## Données

Cet ensemble de données comprend les longueurs des pétales et des sépales de trois espèces différentes d'iris (Setosa, Versicolour et Virginica), stockées dans un tableau numpy.ndarray de 150 x 4.

Télécharger le [dataset](https://scikit-learn.org/1.4/auto_examples/datasets/plot_iris_dataset.html)


Dataset “Iris” :  4 valeurs continues (largeur et longueur de pétale et de sépale) :

`
[[5.1 3.5 1.4 0.2]
 [4.9 3.  1.4 0.2]
 [4.7 3.2 1.3 0.2]
 [4.6 3.1 1.5 0.2]
 [5.  3.6 1.4 0.2]
 [5.4 3.9 1.7 0.4] …
['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
`

1 espèce d’iris (parmi 3) indexé par valeur 0 à 2 :

`
[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2]
`

Noms des espèces : 

`
['setosa' 'versicolor' 'virginica']
`

## Notebooks

### Visualisation des données

D'après le [notebook](https://scikit-learn.org/1.4/auto_examples/datasets/plot_iris_dataset.html)

Utiliser JupyterLite ou un environnement local.

*Notebook* : plot_iris_dataset.ipynb

 ![Visualisation des variables pétale (longueur, largeur)](https://github.com/altomator/Formation_IA/blob/main/iris/petal.png)
  
> L'espèce Setosa est caractérisée par une petite taille de pétales.

### Régression logistique et calcul de la matrice de confusion

D'après le [notebook](https://scikit-learn.org/stable/auto_examples/model_selection/plot_confusion_matrix.html)

*Script* : plot_confusion_matrix.ipynb

![Visualisation de la matrice de confusion](https://github.com/altomator/Formation_IA/blob/main/iris/matrice.png)

> Interprétation : confusion du modèle entre les espèces versicolor et virginica.
