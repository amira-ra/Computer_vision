# Synthèse expérimentale

V2 porte l'IoU moyen de 0,657 à 0,828 sur `testDataset`. Le gain est net sur trois arrière-plans,
incertain sur `background04` et insuffisant sur `background05`.

## Jeux de données

| Jeu | Contenu | Rôle |
|---|---|---|
| `sampleDataset` (SmartDoc) | 3 vidéos, 588 images, un arrière-plan | Développement ; 1 image sur 6 pour les poids de V2 |
| Synthétique `dev` | 240 images avec page, 120 sans | Réglage des poids et du seuil de refus |
| Synthétique `controle` | 240 images avec page, 120 sans | Contrôle, même générateur que `dev` |
| `testDataset` (SmartDoc) | 150 vidéos, 5 arrière-plans, 897 images évaluées (1 sur 30) | Test |

Dans ce projet, « SmartDoc » et `sampleDataset` désignent les mêmes 588 images.

`testDataset` n'a servi à aucun réglage de V2. Les échecs de V1 sur ce jeu ont toutefois guidé le
choix des améliorations et des scènes synthétiques. Il est donc indépendant pour les paramètres,
pas pour la conception.

## Métriques

- **IoU** : aire commune divisée par l'aire de l'union. Un échec de détection compte pour 0.
- **Jaccard SmartDoc** : IoU calculé dans le repère du document, sur `sampleDataset` seulement. Les
  autres jeux utilisent l'IoU dans l'image. Les deux ne se comparent pas directement.
- **Faux positif** : IoU < 0,1. **Mal localisé** : 0,1 <= IoU < 0,5.
- **Erreur des coins** : distance moyenne aux coins annotés, sur les seules images détectées.

## Résultats de test : testDataset

L'évaluation de V2 a été exécutée par l'auteur du projet sur sa machine. Les tableaux sont recalculés à
partir du CSV par image.

| 897 images | V1 | V2 |
|---|---:|---:|
| IoU moyen | 0,657 | 0,828 |
| IoU médian | 0,885 | 0,984 |
| IoU >= 0,5 | 67,6 % | 83,6 % |
| IoU >= 0,75 | 59,4 % | 81,8 % |
| IoU >= 0,9 | 46,5 % | 76,9 % |
| IoU >= 0,95 | 38,2 % | 74,9 % |
| Taux de détection | 99,3 % | 93,2 % |
| Faux positifs | 122 | 6 |
| Mal localisés | 163 | 80 |
| Aucune détection | 6 | 61 |
| Erreur des coins, moyenne / médiane | 192,8 / 27,4 px | 75,8 / 3,0 px |

Gain moyen d'IoU : +0,171, intervalle de confiance à 95 % [+0,128 ; +0,215] (150 vidéos
rééchantillonnées). 507 images progressent de plus de 0,01 et 119 reculent de plus de 0,01.

| Arrière-plan | Images | IoU V1 | IoU V2 | IoU >= 0,9 V1 | IoU >= 0,9 V2 | Refus V2 |
|---|---:|---:|---:|---:|---:|---:|
| background01 | 219 | 0,637 | 0,977 | 39,3 % | 96,3 % | 1 |
| background02 | 214 | 0,611 | 0,972 | 45,8 % | 99,1 % | 2 |
| background03 | 213 | 0,952 | 0,987 | 92,0 % | 100 % | 0 |
| background04 | 153 | 0,688 | 0,615 | 24,2 % | 35,3 % | 36 |
| background05 | 98 | 0,114 | 0,170 | 0 % | 0 % | 22 |

Avec le même poids pour chaque arrière-plan, l'IoU moyen passe de 0,601 à 0,744.

## Résultats de développement

Ces résultats ne mesurent pas la généralisation.

### sampleDataset

| 588 images | V1 | V2 |
|---|---:|---:|
| Jaccard moyen | 0,9643 | 0,9856 |
| Jaccard >= 0,9 | 94,0 % | 100 % |
| Jaccard >= 0,95 | 90,6 % | 99,7 % |
| Erreur des coins, moyenne / médiane | 11,0 / 3,1 px | 3,1 / 2,7 px |

V2 perd plus de 0,01 de Jaccard sur 51 images, avec un recul maximal de 0,033 ; toutes restent
au-dessus de 0,9.

### Synthétique, partition `controle`

| Scène (40 images) | IoU V1 | IoU V2 | IoU >= 0,9 V1 | IoU >= 0,9 V2 |
|---|---:|---:|---:|---:|
| simple | 0,987 | 0,993 | 100 % | 100 % |
| bois | 0,916 | 0,989 | 85,0 % | 100 % |
| blanc sur blanc | 0,902 | 0,936 | 90,0 % | 95,0 % |
| table ronde | 0,911 | 0,986 | 90,0 % | 100 % |
| objets | 0,350 | 0,949 | 7,5 % | 95,0 % |
| gros plan | 0,582 | 0,966 | 45,0 % | 97,5 % |
| **Total (240)** | **0,775** | **0,970** | **69,6 %** | **97,9 %** |

V1 accepte 43 des 120 scènes sans document, V2 en accepte 9. V2 refuse 4 pages présentes.
Cette partition a aussi permis de repérer une erreur dans le calcul de la confiance, corrigée avant
la mesure présentée ici.

### Proportions de la page redressée

Avec les coins annotés de `sampleDataset`, l'erreur médiane du rapport largeur/hauteur passe de 28,8 %
à 1,0 %. Cette erreur n'a pas été mesurée sur `testDataset`.

### Réglage

`ajuster_score.py` refait l'ajustement : les poids obtenus sont proches des poids livrés et les
taux de sélection à IoU >= 0,9 sont identiques ([journal](experiences/journaux/ajustement_poids.txt)).
Le seuil de refus a été choisi sur `dev`. Avec le détecteur final :

| Seuil | Pages acceptées (240) | Scènes vides acceptées (120) |
|---:|---:|---:|
| 2 | 240 | 27 |
| **3** | **239** | **14** |
| 4 | 232 | 0 |
| 5 | 220 | 0 |

## Discussion

- **Ce qui généralise.** Sur `background01` à `03`, absents du développement, V2 atteint 98,5 % à
  IoU >= 0,9 et aucune réponse n'est sous 0,5.
- **Le coût du refus.** Sur 61 images sans détection, V1 se trompait dans 34 cas mais localisait la
  page (IoU >= 0,5) dans 27, dont 25 sur `background04`.
- **L'échec sur background05.** Le jeu synthétique annonçait 95 % sur les scènes encombrées, contre
  0 % en réalité. Les occlusions, les feuilles empilées et les objets voisins y étaient trop simples.
- **Pages communes.** `datasheet001`, `letter001` et `magazine001` existent aussi dans
  `testDataset`. L'IoU de V2 y est de 0,813, contre 0,830 sur les autres pages : rien n'indique
  un avantage.

## Perspectives

Une segmentation de la page par apprentissage profond est une piste justifiée pour `background05`,
car elle dépend moins de bords continus. C'est une hypothèse à vérifier. Une V3 devrait être réglée
sur de nouvelles photos : la régler d'après ces échecs puis la remesurer ici ferait perdre à
`testDataset` son rôle de test.
