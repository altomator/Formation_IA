# Atelier Perceptron

## 1. Entrainement d'un Perceptron

1. Etudier pas à pas le processus d'entrainement du Perceptron : [Démo web Loria](https://mlweb.loria.fr/book/en/perceptron.html)

- bouton *Step by Step* : un point de donnée est utilisé pour l'entrainement
- bouton *Complete Epoch* : tous les points de donnée sont consommés
- bouton *Run till convergence* : le processus complet d'entrainement est lancé (plusieurs *epochs*). Il s'arrête si les paramètres appris n'ont pas changé durant le dernier epoch ou si une limite d'epochs est atteinte (ici 100).
- *Reset* pour recommencer.

![Perceptron](https://github.com/altomator/Formation_IA/blob/main/perceptron/perceptron.jpg)

> Lancer l'entrainement avec les données initiales.
> 
> Ajouter des points de données de manière à ce que les données ne soient plus séparables. Que se passe-t-il ?
   
2. Etudier le processus d'entrainement du Perceptron avec les paramètres suivants : [Démo web Tensorflow](https://playground.tensorflow.org)
   
- Problème = classification
- Paramètres :  
  - 2 entrées X1 et X2
  - 0 couche cachée
  - Activation = Linear
- Données :
  - Dataset linéairement séparable ("gaussien")
  - Bruit = 0

   ![Perceptron](https://github.com/altomator/Formation_IA/blob/main/perceptron/perceptron.png)

> Ajouter du bruit dans les données (*noise* = 50%). Que se passe-t-il ?
> 
> Que se passe-t-il avec le jeu de données "Circle" ?


##  Entrainement d'un Perceptron multicouche 

<i>Section "D. Apprentissage profond" du support de cours</i>

Etudier le processus d'entrainement d'un Perceptron avec les paramètres suivants : [Démo web Tensorflow](https://playground.tensorflow.org)
- Problème = classification
- Paramètres :
  - Fonction d’activation RELU ou sigmoïde
  - 2 entrées
  - 1 couche cachée, 2 Perceptrons par couche
- Données :
  - concentriques


<b>Atelier Python : Entrainement d'un Perceptron multicouche avec keras </b>

- Source : [Iris Neural Network](https://github.com/damiannolan/iris-neural-network/blob/master/iris-neural-network.ipynb)

Entraînement d’un Perceptron multicouche avec Keras : 2 couches cachées

   ![Réseau](https://github.com/altomator/Formation_IA/blob/main/perceptron/reseau.png)

1. Charger le [notebook](https://raw.githubusercontent.com/altomator/Formation_IA/refs/heads/main/perceptron/iris_neural_network.ipynb) dans Google Colab (Fic hie/Ouvrir, onglet Github)
2. Etudier la construction du réseau de neurones. 
3. Produire la matrice de confusion.
   
   ![Visualisation de la matrice de confusion](https://github.com/altomator/Formation_IA/blob/main/perceptron/matrice.png)
