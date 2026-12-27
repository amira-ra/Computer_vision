# Index des résultats

Les dossiers historiques restent à leur emplacement d'origine et ne sont pas modifiés.
Les chemins partent de la racine du projet.

| Jeu | Version | Fichier | Commande |
|---|---|---|---|
| sampleDataset | V1 initiale | `resultats_smartdoc/metriques.csv` | version antérieure, non reproductible avec le code actuel |
| sampleDataset | Étapes de V1 | `resultats_smartdoc_experiences/*/metriques.csv` | étapes intermédiaires, code non conservé |
| sampleDataset | V1 finale | `resultats_smartdoc_experiences/final_candidate_support_hough/metriques.csv` | `evaluate_smartdoc.py sampleDataset --moteur v1` |
| sampleDataset | V2 | `resultats_v2/smartdoc/metriques.csv` | `evaluate_smartdoc.py sampleDataset` |
| Synthétique | V1 et V2 | `resultats_v2/synthetique/*.csv` | `evaluate_synthetique.py sampleDataset --partition P --moteur M` |
| testDataset | V1 initiale | `resultats_testdataset/` | version antérieure |
| testDataset | V1 finale | `resultats_testdataset_final/` | `evaluate_testdataset.py testDataset --step 30 --moteur v1` |
| testDataset | V2 | `experiences/testdataset_v2/` | `evaluate_testdataset.py testDataset --step 30` |

| Journal | Contenu |
|---|---|
| `resultats_v2/comparaison_smartdoc.txt` | V1 et V2 sur les 588 images |
| `resultats_v2/comparaison_synthetique.txt` | V1 et V2 sur la partition `controle` |
| `experiences/journaux/testdataset_v1_v2.txt` | V1 et V2 sur les 897 images, par arrière-plan |
| `experiences/journaux/ajustement_poids.txt` | Poids livrés et poids refaits |
| `experiences/journaux/controle_final.txt` | Contrôle de cette livraison sur une copie neuve |

Les fichiers de `experiences/testdataset_v2/` ont été produits par l'auteur du projet sur sa
machine, puis copiés sans modification.
