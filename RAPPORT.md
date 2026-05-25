# Rapport critique sur la classification des tumeurs cérébrales

## Objectif

Ce rapport compare les performances de ResNet18 et d’EfficientNet-B0 sur la classification d’IRM cérébrales en quatre classes : glioma, meningioma, notumor et pituitary. L’analyse s’appuie sur les matrices de confusion et sur les images Grad-CAM générées pendant l’évaluation.



## Illustrations

### Comparaison globale

| ResNet18 | EfficientNet-B0 |
| --- | --- |
| ![Matrice de confusion ResNet18](outputs/figures/confusion_matrix_resnet18.png) | ![Matrice de confusion EfficientNet-B0](outputs/figures/confusion_matrix_efficientnet_b0.png) |

### Exemples Grad-CAM

| ResNet18 correct sur meningioma | ResNet18 faux négatif sur glioma |
| --- | --- |
| ![ResNet18 meningioma](brain_tumor_readme_assets/resnet_meningioma_gradcam.png) | ![ResNet18 erreur glioma](brain_tumor_readme_assets/resnet_glioma_error_gradcam.png) |

| EfficientNet-B0 correct sur notumor | EfficientNet-B0 correct sur meningioma | EfficientNet-B0 erreur sur glioma |
| --- | --- | --- |
| ![EfficientNet notumor](brain_tumor_readme_assets/efficientnet_notumor_gradcam.png) | ![EfficientNet meningioma](brain_tumor_readme_assets/efficientnet_meningioma_gradcam.png) | ![EfficientNet erreur glioma](brain_tumor_readme_assets/efficientnet_glioma_error_gradcam.png) |

## Analyse quantitative

Les deux modèles obtiennent de très bons résultats globaux, mais ils n’ont pas exactement le même profil d’erreur.

ResNet18 reconnaît correctement 330 gliomas, 396 meningiomas, 400 notumors et 400 pituitaries. Ses erreurs se concentrent surtout sur les gliomes, souvent confondus avec notumor ou meningioma. C’est un point faible important, car une erreur vers notumor correspond à un faux négatif potentiellement critique en contexte médical.

EfficientNet-B0 reconnaît correctement 332 gliomas, 396 meningiomas, 400 notumors et 400 pituitaries. Son score global est donc légèrement meilleur, mais la différence reste faible. Son intérêt principal n’est pas une révolution de l’exactitude, mais un profil d’erreur un peu plus favorable sur certaines images ambiguës.

## Analyse qualitative des Grad-CAM

Les cartes Grad-CAM montrent que les deux réseaux apprennent bien à localiser les régions pertinentes, mais leur comportement n’est pas identique.

Sur les exemples corrects, comme le meningioma de ResNet18 ou les exemples corrects d’EfficientNet-B0, l’attention est bien concentrée sur la masse visible. Cela indique que les modèles ne se contentent pas de bruit global : ils s’appuient réellement sur la zone lésionnelle.

L’exemple le plus problématique côté ResNet18 est l’image de glioma prédite en notumor. La carte d’attention est plus diffuse et moins spécifique à la lésion. Le modèle semble regarder une grande portion de l’image sans isoler correctement l’anomalie. C’est le type d’erreur le plus préoccupant, parce qu’il peut conduire à sous-estimer une tumeur existante.

Du côté d’EfficientNet-B0, l’exemple d’erreur sur glioma est différent : le modèle reste focalisé sur la région anormale, mais il la rattache à une mauvaise classe tumorale, ici meningioma. Ce comportement est imparfait, mais il est moins grave que de conclure à l’absence de tumeur. En pratique médicale, une confusion entre deux tumeurs reste problématique, mais elle conserve l’alerte clinique ; un passage vers notumor est beaucoup plus risqué.

## Lecture critique

Le point fort d’EfficientNet-B0 est donc sa meilleure stabilité sur les cas où une lésion existe déjà, avec des confusions qui restent plus souvent à l’intérieur de la famille tumorale. C’est cohérent avec ton observation : même si le modèle peut parfois hésiter ou surclasser une image ambiguë, l’erreur la plus acceptable est celle qui confond deux tumeurs plutôt que celle qui efface complètement la suspicion tumorale.

ResNet18 paraît, sur les exemples fournis, moins robuste sur les gliomes. Il montre davantage de glissements vers notumor, ce qui est médicalement plus préoccupant. Même si ses cartes Grad-CAM sont parfois correctes, elles sont aussi plus susceptibles d’être trop larges ou peu discriminantes.

Il faut toutefois rester prudent : les images présentées ne suffisent pas à conclure définitivement sur toutes les données. Elles donnent surtout une tendance qualitative. Pour un jugement plus solide, il faudrait compléter avec des métriques par classe, une matrice de confusion normalisée et plusieurs cas d’erreurs par catégorie.

## Conclusion

Les deux modèles sont performants, mais leur intérêt clinique n’est pas exactement le même. ResNet18 produit davantage d’erreurs potentiellement dangereuses lorsqu’il glisse vers notumor. EfficientNet-B0, malgré quelques confusions entre types de tumeurs, conserve plus souvent l’hypothèse tumorale active, ce qui est préférable en contexte médical.

En résumé, si l’objectif est de minimiser le risque de faux négatifs, EfficientNet-B0 apparaît plus rassurant sur les exemples analysés. Si l’objectif est la distinction fine entre sous-types tumoraux, les deux modèles restent encore perfectibles.
