# Modifications

## Finalisation

Le détecteur V2, ses poids et son seuil n'ont pas changé.

| Fichier | Changement | Raison |
|---|---|---|
| `README.md` | Réécrit | Il indiquait que V2 n'était pas évaluée sur `testDataset` et citait des fichiers absents |
| `README_V1.md` | Ajouté | Conserver le README d'origine à l'identique |
| `SYNTHESE_EXPERIMENTALE.md` | Ajouté | Réunir métriques et tableaux, en séparant développement et test |
| `experiences/` | Ajouté | Ranger les résultats V2 de `testDataset`, les journaux et l'index |
| `exemples/`, `generer_exemples.py` | Ajoutés | Images avant/après choisies par une règle fixe, échecs compris |
| `ajuster_score.py` | Ajouté | Rendre vérifiable l'origine des poids |
| `requirements-exact.txt` | Ajouté | Fixer les versions des contrôles finaux |
| `verifier_empreintes.py`, `empreintes.sha256` | Ajoutés | Prouver que code, annotations et résultats sont inchangés |

## De V1 à V2

| Changement | Raison |
|---|---|
| Ouverture morphologique et enveloppe convexe | Couper les filaments qui reliaient la page aux reflets |
| Candidats par zones claires et droites de Hough | Trouver une page dont le contour est interrompu |
| Score mesuré dans l'image, commun à toutes les sources | Écarter les blocs de texte et les moitiés de page |
| Seuil de refus | Éviter de renvoyer un objet quelconque |
| Recalage des côtés | Gagner en précision sur les coins |
| Proportions déduites de la perspective | Corriger la déformation des pages |
| Erreurs gérées : images extrêmes, chemin absent, noms identiques | Éviter plantages et écrasements |
