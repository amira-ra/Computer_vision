#!/usr/bin/env python3
"""Génère les planches avant/après (V1 à gauche, V2 à droite) dans exemples/.

Le choix des images suit une règle fixe, pour ne pas montrer que les meilleurs cas :
  - sampleDataset : pour chaque vidéo, l'image 60 et la pire image de V1 ;
  - synthétique, partition « controle » : la première image de chaque type de scène ;
  - synthétique : toutes les images de « controle » où V2 échoue (IoU < 0,5 ou refus).
Vert : annotation. Rouge : détection.

Usage : python generer_exemples.py sampleDataset [-o exemples]
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

import donnees_synthetiques as synth
from docscan.geometrie import iou_quads
from document_perspective_correction import correct_perspective
from evaluate_smartdoc import load_gt

HAUTEUR = 320
CSV_V1 = "resultats_smartdoc_experiences/final_candidate_support_hough/metriques.csv"
CSV_CONTROLE = "resultats_v2/synthetique/controle_v2.csv"
ICI = os.path.dirname(os.path.abspath(__file__))


def panneau(image, gt, moteur):
    res = correct_perspective(image, moteur)
    vue, epaisseur = image.copy(), max(2, max(image.shape[:2]) // 400)
    cv2.polylines(vue, [np.rint(gt).astype("int32")], True, (0, 200, 0), epaisseur)
    texte = "V1  " if moteur == "v1" else "V2  "
    redresse = np.full((HAUTEUR, 300, 3), 40, "uint8")
    if res["ok"]:
        echelle = np.array([res["small"].shape[1] / image.shape[1], res["small"].shape[0] / image.shape[0]])
        quad = (res["quad"] / echelle).astype("float32")
        cv2.polylines(vue, [np.rint(quad).astype("int32")], True, (0, 0, 255), epaisseur)
        texte += f"IoU {iou_quads(quad, gt):.3f}"
        page = res["warped"]
        k = min(HAUTEUR / page.shape[0], 300 / page.shape[1])
        page = cv2.resize(page, (max(1, int(page.shape[1] * k)), max(1, int(page.shape[0] * k))),
                          interpolation=cv2.INTER_AREA)
        redresse[:page.shape[0], :page.shape[1]] = page
    else:
        texte += "aucun document"
        cv2.putText(redresse, "refus", (105, HAUTEUR // 2), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cadre = np.full((HAUTEUR, 569, 3), 40, "uint8")
    k = min(HAUTEUR / vue.shape[0], 569 / vue.shape[1])
    vue = cv2.resize(vue, (int(vue.shape[1] * k), int(vue.shape[0] * k)), interpolation=cv2.INTER_AREA)
    cadre[:vue.shape[0], :vue.shape[1]] = vue
    cv2.rectangle(cadre, (0, 0), (245, 32), (0, 0, 0), -1)
    cv2.putText(cadre, texte, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.hconcat([cadre, redresse])


def enregistrer(dossier, nom, image, gt):
    chemin = os.path.join(dossier, nom + ".jpg")
    planche = cv2.hconcat([panneau(image, gt, "v1"), panneau(image, gt, "v2")])
    if not cv2.imwrite(chemin, planche, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f"écriture impossible : {chemin}")
    print(chemin)


def lire_csv(chemin):
    with open(os.path.join(ICI, chemin), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="dossier sampleDataset")
    ap.add_argument("-o", "--output", default="exemples")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    pages = synth.pages_reelles(args.dataset)
    if not pages:
        print(f"[ERREUR] aucune page lisible dans {args.dataset}", file=sys.stderr)
        return 1
    v1 = lire_csv(CSV_V1)
    for video in sorted(glob.glob(os.path.join(args.dataset, "input_sample", "*", "*.avi"))):
        nom = os.path.splitext(os.path.basename(video))[0]
        gt, _ = load_gt(glob.glob(os.path.join(args.dataset, "input_sample_groundtruth", "*", nom + ".gt.xml"))[0])
        pire = int(min((l for l in v1 if l["video"] == nom), key=lambda l: float(l["jaccard"]))["frame"])
        voulues = {60: "image", pire: "pire_v1"}
        capture = cv2.VideoCapture(video)
        for indice in range(1, max(voulues) + 1):
            ok, image = capture.read()
            if ok and indice in voulues:
                enregistrer(args.output, f"sampleDataset_{nom}_{voulues[indice]}_{indice:03d}", image, gt[indice])
        capture.release()
    for scene in synth.SCENES:
        enregistrer(args.output, f"synthetique_{scene}_000", *synth.generer(scene, 0, "controle", pages))
    for l in lire_csv(CSV_CONTROLE):
        if l["vide"] == "0" and float(l["iou"]) < 0.5:
            enregistrer(args.output, f"echec_v2_synthetique_{l['scene']}_{int(l['indice']):03d}",
                        *synth.generer(l["scene"], int(l["indice"]), "controle", pages))
    return 0


if __name__ == "__main__":
    sys.exit(main())
