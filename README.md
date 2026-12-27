# Document Perspective Correction using OpenCV

Le programme détecte un document dans une photo, localise ses quatre coins et le redresse.
La version 2 (V2) est le détecteur par défaut ; la version 1 (V1) reste disponible pour
comparaison. Il n'y a pas de réseau de neurones : le pipeline repose sur OpenCV, et les neuf
poids du score viennent d'une régression logistique.

| 897 images de `testDataset` (150 vidéos) | V1 | V2 |
|---|---:|---:|
| IoU moyen | 0,657 | **0,828** |
| Réussite à IoU >= 0,9 | 46,5 % | **76,9 %** |
| Faux positifs (IoU < 0,1) | 122 | **6** |
| Aucune détection | **6** | 61 |

V2 est fiable sur trois des cinq arrière-plans. Elle reste limitée sur `background04` et échoue
sur `background05` (voir [Limites](#limites)). Tous les résultats sont dans
[SYNTHESE_EXPERIMENTALE.md](SYNTHESE_EXPERIMENTALE.md).

![Avant et après](exemples/sampleDataset_magazine001_pire_v1_148.jpg)

*V1 à gauche, V2 à droite. Vert : annotation. Rouge : détection. C'est la pire image de V1 sur
cette vidéo ; [exemples/](exemples/) contient aussi des échecs de V2.*

## Installation

Python 3.10 ou plus récent est conseillé ; les contrôles finaux ont été faits avec Python 3.13.

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux ou macOS
pip install -r requirements.txt
python -m unittest
```

`requirements-exact.txt` contient les versions exactes des contrôles finaux. Les tests passent
aussi avec OpenCV 4.14 ; les IoU peuvent alors varier légèrement d'une image à l'autre.

## Utilisation

```
python document_perspective_correction.py photo.jpg -o sortie       # une image
python document_perspective_correction.py dossier/ -o sortie        # un dossier
python document_perspective_correction.py --demo -o sortie          # images synthétiques
python document_perspective_correction.py photo.jpg --format a4     # proportions A4 imposées
python document_perspective_correction.py photo.jpg --moteur v1     # ancien détecteur
```

Chaque image produit trois fichiers : `_input.jpg`, `_corrige.jpg` (page redressée) et
`_etapes.jpg` (détection, contours et résultat). Le code de retour vaut 1 si une image n'a pas pu
être traitée.

Depuis Python :

```python
import cv2
from document_perspective_correction import correct_perspective

resultat = correct_perspective(cv2.imread("photo.jpg"))
if resultat["ok"]:
    cv2.imwrite("page.jpg", resultat["warped"])
    print(resultat["confidence"], resultat["method"])
```

`resultat["quad"]` est exprimé dans le repère de l'image réduite `resultat["small"]`.

## Pipeline

```
image
  |  validation, conversion en BGR, réduction à 1000 px
  v
cartes de contours : flou gaussien, Canny (adaptatif, faible, CLAHE), fermeture morphologique
  |
  +--> contours nettoyés (ouverture, enveloppe convexe, approxPolyDP)
  +--> zones claires (seuils de clarté, Otsu, seuil local)
  +--> droites de Hough (segments fusionnés, assemblés quatre par quatre)
  v
quadrilatères valides (convexité, aire, angles, côtés)
  |  présélection des 300 mieux bordés
  v
score commun mesuré dans l'image --> recalage des côtés sur le gradient
  |
  +--> score < 3,0 : refus, « aucun document »
  v
proportions réelles --> getPerspectiveTransform --> warpPerspective (pleine résolution)
```

1. **Candidats.** L'ouverture morphologique coupe les filaments de bruit qui reliaient la page aux
   reflets. Les droites de Hough permettent de retrouver un côté visible en partie seulement.
2. **Score.** Somme pondérée de neuf mesures : support des côtés, contraste intérieur/extérieur,
   disparition de la couleur du papier hors de la page, clarté, présence de texte, angles, aire et
   deux mesures de prolongement. Un côté qui continue au-delà du coin indique que le
   quadrilatère coupe la page.
3. **Recalage.** Chaque côté est ajusté sur le maximum de gradient, puis les côtés sont recroisés.
4. **Refus.** Sous le seuil, le programme préfère ne rien renvoyer. `quad_rejected` conserve le
   meilleur candidat écarté.
5. **Proportions.** Le rapport largeur/hauteur est déduit de la perspective, en supposant des
   pixels carrés et un centre optique au milieu de l'image. V1 le lisait sur la longueur des côtés.

## Architecture

| Fichier | Rôle |
|---|---|
| `document_perspective_correction.py` | Point d'entrée : API, ligne de commande, démo, V1 conservée |
| `docscan/candidats.py` | Quadrilatères issus des contours, des zones claires et de Hough |
| `docscan/score.py` | Mesures dans l'image et poids du score |
| `docscan/detection.py` | Enchaînement, recalage, seuil de refus |
| `docscan/geometrie.py` | Ordre des coins, validité, IoU |
| `docscan/redressement.py` | Proportions et homographie |
| `reference_v1/detecteur_v1.py` | Copie figée de V1 |
| `donnees_synthetiques.py` | Générateur du jeu synthétique (partitions `dev` et `controle`) |
| `ajuster_score.py` | Refait l'ajustement des poids, sans modifier le détecteur |
| `evaluate_smartdoc.py`, `evaluate_synthetique.py`, `evaluate_testdataset.py` | Évaluations |
| `comparer_versions.py` | Compare deux CSV image par image |
| `generer_exemples.py` | Planches avant/après |
| `verifier_empreintes.py` | Contrôle que code, annotations et résultats n'ont pas changé |
| `test_document_perspective_correction.py`, `test_docscan.py` | 19 tests unitaires |

## Reproduire les résultats

```
python evaluate_smartdoc.py sampleDataset -o sorties/smartdoc
python evaluate_synthetique.py sampleDataset --partition controle -o sorties/synthetique
python evaluate_testdataset.py CHEMIN/testDataset -o sorties/testdataset --step 30
python comparer_versions.py avant.csv apres.csv
python ajuster_score.py sampleDataset
python generer_exemples.py sampleDataset
python verifier_empreintes.py
```

Ajouter `--moteur v1` aux trois évaluations pour mesurer V1. Écrire dans `sorties/` évite
d'écraser les résultats enregistrés. `testDataset` (environ 1,4 Go) n'est pas fourni avec le
projet. L'index [experiences/README.md](experiences/README.md) relie chaque résultat à son fichier.

## Limites

### background04 : page presque de la couleur de la table

L'IoU moyen baisse de 0,688 (V1) à 0,615 (V2), alors que la réussite à IoU >= 0,9 progresse de
24,2 % à 35,3 %. L'écart d'IoU n'est pas statistiquement établi.

- V2 refuse 36 images sur 153. Dans 25 cas, V1 obtenait un IoU d'au moins 0,5.
- Les 13 mauvaises réponses couvrent en médiane 88 % de l'image, et 12 viennent des zones claires :
  le candidat semble englober la table.
- Exemple de refus : la carte de contours est presque vide
  ([image](experiences/testdataset_v2/comparaisons/background04_datasheet001_avi_frame_121_detection_failed.jpg)).

### background05 : objets posés sur les bords

Aucune image n'atteint un IoU de 0,9 et 3,1 % atteignent 0,5. Un câble, des stylos et des feuilles
empilées masquent ou doublent les bords. V2 peut choisir une revue voisine
([image](experiences/testdataset_v2/comparaisons/background05_datasheet003_avi_frame_61_image-IoU_0_000.jpg)).
Dans 67 des 73 mauvaises réponses, le quadrilatère fait plus de deux fois l'aire de la page. Le jeu
synthétique ne représentait pas correctement ce décor.

### Autres limites

- Un seul document par image, entièrement visible.
- Le sens du texte n'est pas détecté : une page posée de côté reste tournée.
- Les proportions estimées sont moins sûres en vue presque frontale ou sur une image recadrée ;
  `--format a4` impose le rapport A4, mais le choix portrait ou paysage vient encore de l'estimation.
  Sur `demo1_table_bois`, dont la perspective est artificielle, il choisit paysage à tort.
- V2 accepte encore 9 des 120 scènes synthétiques sans document.

## Historique

[README_V1.md](README_V1.md) est le README d'origine, sans modification. Il cite `evaluate.py` et
`resultats_eval/`, absents du projet reçu : ses résultats sur 60 images synthétiques ne sont
donc pas reproductibles. [MODIFICATIONS.md](MODIFICATIONS.md) liste et justifie les changements.
