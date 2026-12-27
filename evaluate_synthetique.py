#!/usr/bin/env python3
"""Évalue un moteur sur le jeu synthétique (coins exacts, graines fixes).

Usage : python evaluate_synthetique.py sampleDataset [--partition dev|controle] [--moteur v1|v2]
"""
import argparse
import csv
import multiprocessing
import os
import sys

import cv2
import numpy as np

import donnees_synthetiques as synth
from docscan.geometrie import iou_quads
from document_perspective_correction import correct_perspective

CHAMPS = ("scene", "indice", "vide", "detecte", "methode", "score", "iou", "err_px", "erreur_proportions_pct")
_pages = []


def _initialiser(pages):
    cv2.setNumThreads(1)
    _pages.extend(pages)


def _evaluer(tache):
    scene, indice, partition, moteur, vide = tache
    image, gt = synth.generer(scene, indice, partition, _pages, vide=vide)
    res = correct_perspective(image, moteur)
    ligne = [scene, indice, int(vide), int(res["ok"]), res.get("method", ""), round(res.get("score", 0.0), 3), "", "", ""]
    if not vide:
        ligne[6] = 0.0
        if res["ok"]:
            echelle = np.array([res["small"].shape[1] / image.shape[1], res["small"].shape[0] / image.shape[0]])
            quad = (res["quad"] / echelle).astype("float32")
            ligne[6] = round(iou_quads(quad, gt), 5)
            decalages = [np.linalg.norm(np.roll(quad, k, axis=0) - gt, axis=1).mean() for k in range(4)]
            ligne[7] = round(float(min(decalages)), 3)
            if ligne[6] >= 0.9:
                h, w = res["warped"].shape[:2]
                rapport = w / h if int(np.argmin(decalages)) % 2 == 0 else h / w
                ligne[8] = round(abs(rapport * np.sqrt(2) - 1) * 100, 2)
    return ligne


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="dossier sampleDataset (source des pages)")
    ap.add_argument("--partition", choices=tuple(synth.GRAINES), default="controle")
    ap.add_argument("--moteur", choices=("v2", "v1"), default="v2")
    ap.add_argument("--par-scene", type=int, default=40)
    ap.add_argument("--processus", type=int, default=os.cpu_count() or 1)
    ap.add_argument("-o", "--output", default="resultats_synthetiques")
    args = ap.parse_args()
    pages = synth.pages_reelles(args.dataset)
    if not pages:
        print(f"[ERREUR] aucune page lisible dans {args.dataset}", file=sys.stderr)
        return 1
    taches = [(s, i, args.partition, args.moteur, False) for s in synth.SCENES for i in range(args.par_scene)]
    taches += [(s, i, args.partition, args.moteur, True) for s in synth.SCENES for i in range(args.par_scene // 2)]
    # « spawn » : un fork après usage d'OpenCV peut bloquer les processus enfants.
    with multiprocessing.get_context("spawn").Pool(args.processus, _initialiser, (pages,)) as pool:
        lignes = pool.map(_evaluer, taches, 4)
    os.makedirs(args.output, exist_ok=True)
    chemin = os.path.join(args.output, f"{args.partition}_{args.moteur}.csv")
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([CHAMPS, *lignes])
    for scene in (*synth.SCENES, "TOTAL"):
        groupe = [l for l in lignes if scene in (l[0], "TOTAL")]
        avec, sans = [l for l in groupe if not l[2]], [l for l in groupe if l[2]]
        iou = np.array([l[6] for l in avec])
        proportions = [l[8] for l in avec if l[8] != ""]
        print(f"{scene:16s} n={len(avec):3d} IoU={iou.mean():.4f} " +
              " ".join(f">={s}:{100 * (iou >= s).mean():5.1f}%" for s in (0.5, 0.75, 0.9, 0.95)) +
              f" non détectés={sum(not l[3] for l in avec):2d} proportions={np.median(proportions) if proportions else float('nan'):4.1f}%"
              f" | scènes vides acceptées={sum(l[3] for l in sans)}/{len(sans)}")
    print(f"CSV : {chemin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
