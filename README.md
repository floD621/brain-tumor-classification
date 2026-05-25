# Brain Tumor Classification

Projet de classification d’IRM cérébrales en quatre classes : glioma, meningioma, notumor et pituitary.

Le but du projet est de comparer deux architectures de vision par apprentissage profond, ResNet18 et EfficientNet-B0, pour identifier la présence et le type de tumeur à partir d’images IRM. Le projet inclut l’entraînement, l’évaluation et une interprétation visuelle avec Grad-CAM.

## Jeu de données

Le dataset utilisé provient de Kaggle : https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Les images sont organisées par classes dans les dossiers suivants :

- `data/Training/`
- `data/Testing/`

## Modèles utilisés

- ResNet18
- EfficientNet-B0

Les deux modèles sont entraînés pour prédire l’une des quatre classes suivantes :

- glioma
- meningioma
- notumor
- pituitary

## Structure du projet

- `train_resnet18.py` : entraînement de ResNet18
- `train_efficienetb0` : entraînement d’EfficientNet-B0
- `evaluate_resnet18.py` : évaluation de ResNet18
- `evaluate_efficienetb0.py` : évaluation d’EfficientNet-B0
- `gradcam_resnet18.py` : génération des cartes Grad-CAM pour ResNet18
- `gradcam_efficientnetb0.py` : génération des cartes Grad-CAM pour EfficientNet-B0
- `outputs/` : résultats générés par l’exécution des scripts
- `brain_tumor_readme_assets/` : images utilisées dans ce README

## Résultats visuels

### Matrices de confusion

| ResNet18 | EfficientNet-B0 |
| --- | --- |
| ![Matrice de confusion ResNet18](brain_tumor_readme_assets/confusion_matrix_resnet18.png) | ![Matrice de confusion EfficientNet-B0](brain_tumor_readme_assets/confusion_matrix_efficientnet_b0.png) |

### Exemples Grad-CAM

| ResNet18 sur meningioma | ResNet18 en erreur sur glioma |
| --- | --- |
| ![ResNet18 meningioma](brain_tumor_readme_assets/resnet_meningioma_gradcam.png) | ![ResNet18 erreur glioma](brain_tumor_readme_assets/resnet_glioma_error_gradcam.png) |

| EfficientNet-B0 sur notumor | EfficientNet-B0 sur meningioma | EfficientNet-B0 en erreur sur glioma |
| --- | --- | --- |
| ![EfficientNet notumor](brain_tumor_readme_assets/efficientnet_notumor_gradcam.png) | ![EfficientNet meningioma](brain_tumor_readme_assets/efficientnet_meningioma_gradcam.png) | ![EfficientNet erreur glioma](brain_tumor_readme_assets/efficientnet_glioma_error_gradcam.png) |

## Ce que montre le projet

Ce projet ne se limite pas à une simple prédiction de classe. Il permet aussi de visualiser où le modèle regarde dans l’image grâce à Grad-CAM. Cela aide à comprendre si la décision repose vraiment sur la zone de la tumeur ou sur des éléments parasites.

Un point important dans ce projet est la différence entre les types d’erreurs :

- une confusion entre deux tumeurs reste une erreur, mais conserve l’hypothèse médicale de présence d’une lésion ;
- une prédiction `notumor` sur une image qui contient une tumeur est plus critique, car elle peut masquer un cas pathologique.

Dans ce contexte, EfficientNet-B0 a montré un comportement intéressant sur plusieurs exemples, en restant souvent dans la famille tumorale même lorsqu’il se trompe sur le sous-type.

## Utilisation

Les scripts peuvent être exécutés séparément selon l’étape souhaitée :

```bash
python train_resnet18.py
python train_efficienetb0
python evaluate_resnet18.py
python evaluate_efficienetb0.py
python gradcam_resnet18.py
python gradcam_efficientnetb0.py
```

## Licence

Ce projet est distribué sous une licence personnalisée qui autorise l’utilisation et la modification, avec obligation de citer Florent Dupont dans les travaux publiés qui utilisent ce projet.