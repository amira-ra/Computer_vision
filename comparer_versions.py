#!/usr/bin/env python3
"""Compare deux CSV d'évaluation, image par image, avec un intervalle de confiance par vidéo.

Usage : python comparer_versions.py avant.csv apres.csv
Accepte les CSV de evaluate_smartdoc.py et de evaluate_testdataset.py.
"""
import csv
import sys

import numpy as np

SEUILS = (0.5, 0.75, 0.9, 0.95)


def lire(chemin):
    resultat = {}
    with open(chemin, encoding="utf-8", newline="") as f:
        for l in csv.DictReader(f):
            iou = l.get("jaccard", l.get("image_iou"))
            if iou in ("", None):
                continue
            erreur = l.get("err_px", l.get("corner_mean_px"))
            cle = (l.get("background", ""), l["video"], int(l["frame"]))
            resultat[cle] = (float(iou), float(erreur) if erreur else np.nan)
    return resultat


def resume(nom, valeurs):
    iou, erreur = valeurs[:, 0], valeurs[:, 1]
    echecs = np.isnan(erreur)
    fini = erreur[~echecs]
    print(f"{nom:6s} IoU={iou.mean():.4f} " + " ".join(f">={s}:{100 * (iou >= s).mean():5.1f}%" for s in SEUILS) +
          f" détection={100 * (~echecs).mean():5.1f}% échecs={echecs.sum()} faux positifs(<0,1)={((iou < 0.1) & ~echecs).sum()}"
          f" mal localisés={((iou >= 0.1) & (iou < 0.5)).sum()} coins moy={fini.mean() if len(fini) else np.nan:.1f}px"
          f" méd={np.median(fini) if len(fini) else np.nan:.1f}px")


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    avant, apres = lire(sys.argv[1]), lire(sys.argv[2])
    if avant.keys() != apres.keys():
        print("[ERREUR] les deux CSV ne portent pas sur les mêmes images", file=sys.stderr)
        return 1
    cles = sorted(avant)
    a, b = np.array([avant[k] for k in cles]), np.array([apres[k] for k in cles])
    for groupe in sorted({k[0] or k[1] for k in cles}) + ["TOTAL"]:
        m = np.array([groupe in (k[0] or k[1], "TOTAL") for k in cles])
        print(f"--- {groupe} ({m.sum()} images)")
        resume("avant", a[m])
        resume("après", b[m])
    d = b[:, 0] - a[:, 0]
    videos = sorted({k[:2] for k in cles})
    sommes = np.array([[d[i] for i, k in enumerate(cles) if k[:2] == v] and
                       (sum(d[i] for i, k in enumerate(cles) if k[:2] == v), sum(k[:2] == v for k in cles))
                       for v in videos])
    rng = np.random.default_rng(0)
    tirages = sommes[rng.integers(0, len(videos), (4000, len(videos)))].sum(axis=1)
    bas, haut = np.percentile(tirages[:, 0] / tirages[:, 1], [2.5, 97.5])
    print(f"Écart moyen {d.mean():+.4f} ; mieux (> 0,01) : {(d > 0.01).sum()} ; moins bien (< -0,01) : {(d < -0.01).sum()} ; "
          f"pire recul {d.min():+.4f}")
    print(f"IC 95 % de l'écart, {len(videos)} vidéos rééchantillonnées : [{bas:+.4f} ; {haut:+.4f}]"
          + ("  (trop peu de vidéos pour conclure)" if len(videos) < 10 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
