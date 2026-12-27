# Sujet 11 : Document Perspective Correction

Redressement automatique d'un document photographié en perspective
(Canny, Hough, détection de quadrilatère, homographie OpenCV).
Évalué sur SmartDoc (Challenge 1, ICDAR 2015), jeu `sampleDataset`.

## Contenu

| Fichier | Rôle |
|---|---|
| `document_perspective_correction.py` | Pipeline complet + CLI + démo |
| `evaluate_smartdoc.py` | Évaluation sur SmartDoc (vidéos + vérité terrain XML) |
| `evaluate.py` | Évaluation sur images synthétiques (vérité terrain connue) |
| `resultats_smartdoc/` | Métriques par image (`metriques.csv`), exemples et pires cas |
| `resultats/`, `resultats_eval/` | Sorties démo et évaluation synthétique |

## Installation et utilisation

```
pip install opencv-python numpy
python document_perspective_correction.py photo.jpg -o sortie      # une image
python document_perspective_correction.py dossier/ -o sortie       # un dossier
python document_perspective_correction.py --demo -o resultats      # démo synthétique
python evaluate_smartdoc.py sampleDataset -o resultats_smartdoc    # SmartDoc
```

Testé avec OpenCV 5.0 et NumPy 2.5 (compatible OpenCV 4.x).

## Pipeline

1. **Prétraitement** : niveaux de gris, flou gaussien 5x5, Canny à seuils
   adaptatifs (0,66 et 1,33 fois la médiane), fermeture morphologique.
2. **Extraction de caractéristiques** :
   - Hough probabiliste (`HoughLinesP`) pour les segments de droite ;
   - quadrilatères convexes (`approxPolyDP`), filtrés par l'aire, la distinction
     des coins, les longueurs des côtés et des angles compatibles avec la perspective ;
   - classement des candidats selon leur taille (préférence souple, non éliminatoire),
     leurs angles, le parallélisme des côtés opposés, leur proximité des bords et
     le support des quatre côtés dans la carte de contours ;
   - comparaison du Canny adaptatif avec le Canny à seuils bas (CLAHE) et la
     segmentation couleur (distance Lab au fond + Otsu) ; une carte de secours ne
     remplace le Canny adaptatif que si son score est nettement supérieur ;
   - dernier recours Hough : paires de lignes suffisamment longues et séparées,
     dont les intersections doivent former un quadrilatère valide ; lorsqu'un
     candidat de contour existe, Hough est essayé sur les quadrilatères petits et
     peu confiants ; il ne remplace le contour que si son support est nettement
     supérieur et si les deux régions détectées diffèrent réellement.
3. **Matrice de transformation** : `getPerspectiveTransform` sur les coins ordonnés
   (haut-gauche, haut-droit, bas-droit, bas-gauche), calculée à pleine résolution.
   Cet ordre est défini dans le repère de l'image ; il ne déduit pas l'orientation
   sémantique du texte et une forte rotation peut donc faire tourner la sortie de
   90 degrés. Pas d'apprentissage statistique : calcul géométrique direct.
4. **Inférence** : `warpPerspective` (interpolation bicubique).

## Résultats sur SmartDoc (vraies données)

Les chiffres ci-dessous sont les résultats historiques enregistrés avant
l'amélioration de la sélection des quadrilatères (étape 2).

3 vidéos de `sampleDataset` (datasheet001, letter001, magazine001), 1920x1080,
588 images, coins annotés image par image. Métrique : indice de Jaccard officiel
SmartDoc (quadrilatère détecté projeté dans le repère du document par
l'homographie de la vérité terrain).

| Vidéo | Images | Jaccard moyen | Succès (J >= 0,9) |
|---|---|---|---|
| datasheet001 | 214 | 0,959 | 91,6 % |
| letter001 | 176 | 0,964 | 97,2 % |
| magazine001 | 198 | 0,926 | 84,3 % |
| **Global** | **588** | **0,949** | **90,8 %** |

- Détection réussie : 588 / 588 (aucune image sans quadrilatère).
- Erreur des coins : médiane 3,4 px, moyenne 14,4 px (0,65 % de la diagonale).
- La moyenne est tirée par quelques images mal détectées (17 images avec J < 0,5).

Par méthode :

| Méthode | Images | Jaccard moyen | Succès |
|---|---|---|---|
| Contour (Canny adaptatif) | 388 | 0,983 | 99,7 % |
| Canny à seuils bas (repli) | 200 | 0,883 | 73,5 % |

La méthode principale est très fiable. Les images difficiles (papier blanc sur
table claire, flou de mouvement) passent par le repli, moins précis : il peut
retenir un bloc de texte ou le bord de la table (voir les fichiers `*_pire_*.jpg`).

### Historique honnête des réglages

- Version initiale (documents exigés à plus de 10 % de l'image, Canny seul) :
  détection 69,7 %, Jaccard moyen 0,675.
- Après abaissement de la surface minimale, repli à seuils bas, validation des
  angles et des côtés : détection 100 %, Jaccard moyen 0,949.
- Un score de contraste pour choisir parmi les candidats a été essayé puis abandonné
  (il dégradait le résultat à 0,900, en choisissant le bord de la table).

Les paramètres ont été réglés en regardant ces 3 mêmes vidéos : les chiffres
historiques sont donc à comparer avec la validation indépendante sur `testDataset`
présentée ci-dessous.

### Expériences progressives sur sampleDataset

Les anciennes métriques dans `resultats_smartdoc/` sont conservées. Un nouveau
passage de référence avec le code présent avant ces changements donne 0,9579 de
Jaccard moyen et 93,2 % de succès (548/588). Il diffère du CSV historique
(0,9492 et 90,8 %), qui correspond à une version antérieure du détecteur.

| Variante | Jaccard moyen | Succès (J >= 0,9) | Frames J < 0,5 | Erreur moyenne des coins |
|---|---:|---:|---:|---:|
| Référence recalculée | 0,9579 | 93,2 % (548/588) | 13 | 12,6 px |
| Support des quatre côtés | 0,9616 | 93,7 % (551/588) | 11 | 11,7 px |
| Support + Hough sélectif | **0,9643** | **94,0 % (553/588)** | **8** | **11,0 px** |

Le support des côtés améliore 47 frames sans en dégrader aucune. Hough est
maintenant essayé uniquement pour un candidat de score inférieur à 0,55 et
couvrant moins de 8 % de l'image ; il ne le remplace que si son score dépasse
celui du contour de plus de 0,30 et si le recouvrement des régions est inférieur
à 0,80. Cette variante a remplacé le contour sur 3 frames, sans régression par
frame par rapport à la variante support seule. Le déclenchement sélectif ajoute
environ 11 % au temps sur un benchmark local de 80 frames `datasheet001`
(mesure indicative).

Les sorties CSV et exemples sont séparés dans
`resultats_smartdoc_experiences/baseline_reference/`,
`candidate_support/` et `final_candidate_support_hough/`. Les comparaisons
avant/après sont dans `resultats_smartdoc_experiences/comparaisons/`, par exemple
[`letter001`, frame 22](resultats_smartdoc_experiences/comparaisons/candidate_support/letter001_frame_22_before-after.jpg)
et [`datasheet001`, frame 151](resultats_smartdoc_experiences/comparaisons/hough_selective/datasheet001_frame_151_before-after.jpg).

`order_points` ne nécessitait pas de changement algorithmique : ses tests sur
rotations, losange et perspective confirment un ordre cyclique stable, et
`warpPerspective` envoie les coins aux destinations attendues. L'orientation
sémantique (portrait/paysage du texte) demeure indéductible à partir des seuls
quatre sommets ; la convention retenue est celle du repère image décrite plus haut.

## Validation indépendante sur testDataset

L'archive `testDataset.tar.gz` contient 150 vidéos et 150 annotations XML, réparties
sur `background01` à `background05` (30 vidéos par arrière-plan). Les annotations
couvrent 24 889 frames ; les quatre coins sont présents pour chaque frame, mais
les XML ne donnent pas les dimensions physiques des documents. Le Jaccard SmartDoc
officiel, calculé dans le repère du document, n'est donc pas reproductible sans
supposer un format de page. L'évaluateur rapporte à la place l'IoU des polygones
dans l'image et l'erreur des coins en pixels. L'erreur géométrique des coins
utilise la meilleure correspondance cyclique entre sommets ; le CSV conserve
aussi `corner_ordered_mean_px`, l'erreur dans l'ordre brut renvoyé par le détecteur.

La mesure ci-dessous prend une frame sur 30 par vidéo, à partir de la frame 1,
soit 897 frames échantillonnées sur les 150 clips. Les paramètres du détecteur
n'ont pas été ajustés sur ce jeu. `IoU >= 0,5` est un seuil diagnostique en
coordonnées image, pas le seuil officiel SmartDoc.

| Arrière-plan | Frames | Détection | IoU image moyen | Succès (IoU >= 0,5) | Faux positifs (IoU < 0,1) | Erreur moyenne des coins alignée (px) |
|---|---:|---:|---:|---:|---:|---:|
| background01 | 219 | 100,0 % | 0,6232 | 68,5 % | 47 | 194,765 |
| background02 | 214 | 97,2 % | 0,6040 | 61,2 % | 13 | 228,587 |
| background03 | 213 | 100,0 % | 0,9520 | 97,7 % | 3 | 17,243 |
| background04 | 153 | 100,0 % | 0,7111 | 77,1 % | 6 | 102,454 |
| background05 | 98 | 100,0 % | 0,1189 | 1,0 % | 52 | 595,321 |
| **Global** | **897** | **99,3 %** | **0,6566** | **67,8 %** | **121** | **188,428** |

Le taux de détection seul masque les faux positifs : dans `background05`, le
détecteur renvoie un quadrilatère pour chaque frame échantillonnée, mais presque
tous sont mal placés. L'erreur moyenne des coins est calculée sur les seules
détections et après le meilleur alignement cyclique des quatre sommets. Les
comparaisons originales/corrigées et les deux CSV sont dans `resultats_testdataset/`.
Pour reproduire l'échantillonnage :

```
python evaluate_testdataset.py CHEMIN/testDataset -o resultats_testdataset --step 30
```

Utiliser `--step 1` pour mesurer toutes les frames. L'algorithme de détection reste
inchangé par rapport à l'étape 2 ; cette validation met en évidence une forte
dépendance à l'arrière-plan et ne permet pas de revendiquer le score officiel
SmartDoc.

## Résultats synthétiques (60 images)

Détection 60/60, erreur moyenne des coins 2,38 px, IoU moyen 0,9906. Ces images sont
plus faciles que les vraies : elles valident la chaîne, pas la robustesse.

## Limites

- Fond de couleur proche du papier, document partiellement hors cadre, flou fort :
  la détection peut se tromper (repli à seuils bas).
- Un seul document par image est supposé.
- Le rapport largeur/hauteur de sortie vient des côtés du quadrilatère ; on peut
  imposer un format fixe (A4) dans `compute_perspective_matrix`.
- Seul `sampleDataset` (3 vidéos) a été évalué.

## Pistes d'amélioration

- Lissage temporel entre images successives (le jeu est composé de vidéos), pour
  rejeter les sauts de détection.
- Choisir le quadrilatère par vote entre plusieurs cartes de contours.
