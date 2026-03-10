# AR Dragon 3D - Réalité Augmentée avec OpenCV

Projet de réalité augmentée qui affiche un modèle 3D de dragon animé sur un marqueur ArUco détecté par webcam.

## Fonctionnalités

- Détection de marqueur ArUco (6x6, ID 0) en temps réel via webcam
- Chargement d'un modèle 3D au format FBX avec texture
- Rendu 3D avec éclairage et tri par profondeur (painter's algorithm)
- Animation procédurale : rotation, balancement et mouvement vertical

## Prérequis

- Python 3.10+
- Webcam
- Marqueur ArUco imprimé (généré par `marqueur.py`)

## Installation

```bash
pip install opencv-python numpy assimp-py
```

## Utilisation

1. Générer le marqueur ArUco :
   ```bash
   python marqueur.py
   ```
2. Imprimer ou afficher `marqueur_aruco_bord_blanc.png`
3. Lancer le programme :
   ```bash
   python code_objet3d_fbx.py
   ```
4. Montrer le marqueur face à la webcam — le dragon apparaît dessus
5. Appuyer sur `q` pour quitter

## Structure du projet

| Fichier / Dossier     | Description                                         |
| --------------------- | --------------------------------------------------- |
| `code_objet3d_fbx.py` | Programme principal AR avec dragon texturé et animé |
| `marqueur.py`         | Génération du marqueur ArUco                        |
| `source/`             | Modèles 3D FBX                                      |
| `textures/`           | Textures du modèle (diffuse, normal map)            |

## Modèle 3D

Modèle utilisé : **Black Dragon with Idle Animation**

Source : [Sketchfab](https://sketchfab.com/3d-models/black-dragon-with-idle-animation-fb0053a2e59b43868e934c239bf4eb36#download)
