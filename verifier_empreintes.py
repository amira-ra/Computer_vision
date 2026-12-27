#!/usr/bin/env python3
"""Vérifie que le détecteur, les annotations et les résultats enregistrés n'ont pas changé.

Usage : python verifier_empreintes.py             compare à empreintes.sha256
        python verifier_empreintes.py --creer     (ré)écrit empreintes.sha256
"""
import hashlib
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
FICHIER = os.path.join(ICI, "empreintes.sha256")
SUIVIS = ("docscan", "reference_v1", "document_perspective_correction.py", "sampleDataset", "resultats",
          "resultats_smartdoc", "resultats_smartdoc_experiences", "resultats_testdataset",
          "resultats_testdataset_final", "resultats_v2",
          "experiences/testdataset_v2", "metriques.csv")
# Code Python : fins de ligne normalisées, pour rester valable après un passage par Windows ou Git.
TEXTE = (".py",)


def empreinte(chemin):
    with open(chemin, "rb") as f:
        contenu = f.read()
    if chemin.endswith(TEXTE):
        contenu = contenu.replace(b"\r\n", b"\n")
    return hashlib.sha256(contenu).hexdigest()


def fichiers():
    for racine in SUIVIS:
        chemin = os.path.join(ICI, racine)
        if os.path.isfile(chemin):
            yield racine
        for dossier, sous, noms in os.walk(chemin):
            sous[:] = sorted(s for s in sous if s != "__pycache__")
            for nom in sorted(noms):
                yield os.path.relpath(os.path.join(dossier, nom), ICI).replace(os.sep, "/")


def main():
    if "--creer" in sys.argv:
        lignes = [f"{empreinte(os.path.join(ICI, f))}  {f}\n" for f in fichiers()]
        with open(FICHIER, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lignes)
        print(f"{len(lignes)} empreintes enregistrées")
        return 0
    modifies, absents, total = [], [], 0
    with open(FICHIER, encoding="utf-8") as f:
        for ligne in f:
            attendu, nom = ligne.rstrip("\n").split("  ", 1)
            chemin, total = os.path.join(ICI, nom), total + 1
            if not os.path.isfile(chemin):
                absents.append(nom)
            elif empreinte(chemin) != attendu:
                modifies.append(nom)
    for titre, noms in (("MODIFIÉ", modifies), ("ABSENT", absents)):
        for nom in noms:
            print(f"[{titre}] {nom}")
    print(f"{total - len(modifies) - len(absents)}/{total} fichiers identiques")
    return 1 if modifies or absents else 0


if __name__ == "__main__":
    sys.exit(main())
