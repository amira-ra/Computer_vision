#!/usr/bin/env python3
"""Refait l'ajustement des poids du score de V2 et le compare aux poids livrés.

Le script ne modifie rien : les poids de docscan/score.py sont des valeurs arrondies d'un
ajustement précédent. Données : partition synthétique « dev » et une image sur six de
sampleDataset. La partition « controle » sert seulement à mesurer ; testDataset n'est
jamais lu.

Usage : python ajuster_score.py sampleDataset
"""
import argparse
import glob
import multiprocessing
import os
import sys

import cv2
import numpy as np

import donnees_synthetiques as synth
from docscan import detection
from docscan.geometrie import iou_quads
from docscan.score import POIDS, Mesures, caracteristiques, noter

NOMS = list(POIDS)
_pages = []


def _initialiser(pages):
    cv2.setNumThreads(1)
    _pages.extend(pages)


def _reduire(image, quad):
    k = min(1.0, 1000 / max(image.shape[:2]))
    return cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (quad * k).astype("float32")


def _exemple(image, gt):
    """Caractéristiques et IoU d'un échantillon de candidats : bien notés, proches, aléatoires."""
    quads = detection.generer_candidats(image)[0]
    if len(quads) == 0:
        return None
    mesures = Mesures(image)
    proximite = np.minimum.reduce([np.abs(np.roll(quads, k, 1) - gt).sum((1, 2)) for k in range(4)])
    choix = np.unique(np.concatenate([np.argsort(-noter(quads, mesures))[:120], np.argsort(proximite)[:25],
                                      np.random.default_rng(0).integers(0, len(quads), 60)]))
    c = caracteristiques(quads[choix], mesures)
    return np.stack([c[n] for n in NOMS], 1), np.array([iou_quads(q, gt) for q in quads[choix]])


def _synthetique(tache):
    scene, indice, partition = tache
    return _exemple(*_reduire(*synth.generer(scene, indice, partition, _pages)))


def _video(arguments):
    chemin_video, chemin_gt, retenues = arguments
    from evaluate_smartdoc import load_gt
    gt, _ = load_gt(chemin_gt)
    capture, indice, resultat = cv2.VideoCapture(chemin_video), 0, []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        indice += 1
        if indice in retenues:
            resultat.append(_exemple(*_reduire(image, gt[indice])))
    capture.release()
    return resultat


def videos(dataset):
    """Une image annotée sur six, dans l'ordre (vidéo, image)."""
    from evaluate_smartdoc import load_gt
    entrees = []
    for video in sorted(glob.glob(os.path.join(dataset, "input_sample", "*", "*.avi"))):
        nom = os.path.splitext(os.path.basename(video))[0]
        gt = glob.glob(os.path.join(dataset, "input_sample_groundtruth", "*", nom + ".gt.xml"))[0]
        entrees += [(video, gt, i) for i, q in sorted(load_gt(gt)[0].items()) if q is not None]
    gardees = entrees[::6]
    return [(v, g, {i for w, _, i in gardees if w == v}) for v, g in dict.fromkeys((v, g) for v, g, _ in gardees)]


def ajuster(exemples, regularisation=0.003, iterations=1500):
    """Régression logistique « par liste » : le candidat au meilleur IoU doit avoir la meilleure note."""
    echelle = np.concatenate([x for x, _ in exemples]).std(0) + 1e-6
    donnees = []
    for x, iou in exemples:
        if iou.max() >= 0.7:
            cible = np.exp((iou - iou.max()) / 0.03)
            donnees.append((x / echelle, cible / cible.sum()))
    w = m = v = np.zeros(len(NOMS))
    for i in range(1, iterations + 1):          # descente de gradient Adam
        g = 2 * regularisation * w
        for x, cible in donnees:
            s = x @ w
            p = np.exp(s - s.max())
            g = g + x.T @ (p / p.sum() - cible) / len(donnees)
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g * g
        w = w - 0.05 * (m / (1 - 0.9 ** i)) / (np.sqrt(v / (1 - 0.99 ** i)) + 1e-8)
    return w / echelle


def mesurer(poids, exemples):
    iou = np.array([y[np.argmax(x @ poids)] for x, y in exemples])
    return f"IoU={iou.mean():.4f}  >=0,9 : {100 * (iou >= 0.9).mean():.1f} %"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="dossier sampleDataset")
    ap.add_argument("--processus", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    pages = synth.pages_reelles(args.dataset)
    if not pages:
        print(f"[ERREUR] aucune page lisible dans {args.dataset}", file=sys.stderr)
        return 1
    with multiprocessing.get_context("spawn").Pool(args.processus, _initialiser, (pages,)) as pool:
        attente = pool.map_async(_video, videos(args.dataset), 1)
        jeux = {p: [e for e in pool.map(_synthetique, [(s, i, p) for s in synth.SCENES for i in range(40)], 4) if e]
                for p in ("dev", "controle")}
        reels = [e for lot in attente.get() for e in lot if e]
    livres, refaits = np.array(list(POIDS.values())), ajuster(jeux["dev"] + reels)
    print(f"{'caractéristique':22s}{'livré':>9s}{'refait':>9s}")
    for nom, a, b in zip(NOMS, livres, refaits):
        print(f"{nom:22s}{a:9.2f}{b:9.2f}")
    print("Sélection sur un échantillon de candidats, avant recalage et sans refus :")
    for nom, exemples in (("dev", jeux["dev"]), ("sampleDataset (1/6)", reels), ("controle", jeux["controle"])):
        print(f"  {nom:20s} n={len(exemples):3d}  livré {mesurer(livres, exemples)}  |  refait {mesurer(refaits, exemples)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
