#!/usr/bin/env python3
"""
Évaluation sur SmartDoc (Challenge 1, vidéos + vérité terrain XML par image).

Métriques :
  - Indice de Jaccard officiel SmartDoc : le quadrilatère détecté est projeté dans
    le repère du document (homographie issue de la vérité terrain), puis comparé
    au rectangle de référence (IoU).
  - Erreur des 4 coins en pixels (image d'origine) et en % de la diagonale.
  - Taux de détection, taux de succès (Jaccard >= 0,9).

Usage : python evaluate_smartdoc.py DOSSIER_sampleDataset [-o sortie] [--step 1]
"""
import argparse
import csv
import glob
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from document_perspective_correction import correct_perspective, make_debug_panel


def _positive_int(value):
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("doit être un entier strictement positif") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("doit être un entier strictement positif")
    return result


def load_gt(xml_path):
    """Retourne ({frame: coins (tl,tr,br,bl) ou None}, (largeur_mm, hauteur_mm))."""
    root = ET.parse(xml_path).getroot()
    shape = root.find("object_shape")
    size = (float(shape.get("width")), float(shape.get("height")))
    frames = {}
    for fr in root.iter("frame"):
        idx = int(fr.get("index"))
        if fr.get("rejected") == "true":
            frames[idx] = None
            continue
        p = {pt.get("name"): (float(pt.get("x")), float(pt.get("y"))) for pt in fr.findall("point")}
        frames[idx] = np.array([p["tl"], p["tr"], p["br"], p["bl"]], dtype="float32")
    return frames, size


def jaccard(pred, gt, size):
    """Jaccard SmartDoc : projection dans le repère document via l'homographie GT."""
    w, h = size
    ref = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype="float32")
    H = cv2.getPerspectiveTransform(gt, ref)
    p = cv2.perspectiveTransform(pred.reshape(1, 4, 2).astype("float32"), H).reshape(4, 2)
    if not cv2.isContourConvex(p.astype("float32").reshape(-1, 1, 2)):
        p = cv2.convexHull(p.astype("float32")).reshape(-1, 2)
    inter, _ = cv2.intersectConvexConvex(p.astype("float32"), ref)
    union = cv2.contourArea(p) + w * h - inter
    return float(inter / union) if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("-o", "--output", default="resultats_smartdoc")
    ap.add_argument("--step", type=_positive_int, default=1, help="1 image sur N")
    ap.add_argument("--moteur", choices=("v2", "v1"), default="v2", help="v1 : ancien détecteur")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    videos = sorted(glob.glob(os.path.join(args.dataset, "input_sample*", "*", "*.avi")))
    rows = []
    had_video_error = False
    for vp in videos:
        name = os.path.splitext(os.path.basename(vp))[0]
        gts = glob.glob(os.path.join(args.dataset, "input_sample_groundtruth", "*", name + ".gt.xml"))
        if not gts:
            print(f"[AVERTISSEMENT] vérité terrain introuvable pour {vp}", file=sys.stderr)
            continue
        gt_frames, size = load_gt(gts[0])
        expected = {
            idx: gt for idx, gt in gt_frames.items()
            if gt is not None and (idx - 1) % args.step == 0
        }
        cap = cv2.VideoCapture(vp)
        i, saved, jac_list = 0, 0, []
        processed = set()
        worst = (2.0, None, None)
        read_frames = 0
        try:
            if not cap.isOpened():
                print(f"[ERREUR] impossible d'ouvrir la vidéo : {vp}", file=sys.stderr)
                had_video_error = True
            else:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    i += 1
                    read_frames += 1
                    gt = expected.get(i)
                    if gt is None:
                        continue
                    processed.add(i)
                    res = correct_perspective(frame, args.moteur)
                    if not res["ok"]:
                        rows.append([name, i, "echec", "", "", 0.0])
                        jac_list.append(0.0)
                        continue
                    scale_xy = np.array([
                        res["small"].shape[1] / frame.shape[1],
                        res["small"].shape[0] / frame.shape[0],
                    ], dtype="float32")
                    pred = res["quad"] / scale_xy
                    diag = np.hypot(*frame.shape[:2])
                    err = float(np.linalg.norm(pred - gt, axis=1).mean())
                    j = jaccard(pred, gt, size)
                    rows.append([name, i, res["method"], round(err, 2), round(err / diag * 100, 3), round(j, 4)])
                    jac_list.append(j)
                    if j < worst[0]:
                        worst = (j, frame.copy(), res)
                    if saved < 2 and i % 60 == 0:  # quelques exemples visuels
                        cv2.imwrite(os.path.join(args.output, f"{name}_f{i}_etapes.jpg"), make_debug_panel(frame, res))
                        cv2.imwrite(os.path.join(args.output, f"{name}_f{i}_corrige.jpg"), res["warped"])
                        saved += 1
        finally:
            cap.release()

        if read_frames == 0:
            print(f"[ERREUR] aucune image lisible dans la vidéo : {vp}", file=sys.stderr)
            had_video_error = True
        missing = sorted(set(expected) - processed)
        if missing:
            print(f"[ERREUR] {vp} : {len(missing)} frame(s) annotée(s) non lue(s)", file=sys.stderr)
            had_video_error = True
            for frame_index in missing:
                rows.append([name, frame_index, "echec", "", "", 0.0])
                jac_list.append(0.0)

        if worst[1] is not None:  # pire cas, pour analyse honnête des échecs
            cv2.imwrite(os.path.join(args.output, f"{name}_pire_j{worst[0]:.2f}.jpg"),
                        make_debug_panel(worst[1], worst[2]))
        if jac_list:
            jl = np.array(jac_list)
            print(f"{name:14s} images={len(jl):4d}  Jaccard moyen={jl.mean():.4f}  succès(>=0,9)={(jl >= 0.9).mean() * 100:5.1f} %")

    if not rows:
        print("[ERREUR] aucune frame annotée et évaluable trouvée", file=sys.stderr)
        return 1
    with open(os.path.join(args.output, "metriques.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "frame", "methode", "err_px", "err_pct_diag", "jaccard"])
        w.writerows(rows)

    ok_rows = [r for r in rows if r[2] != "echec"]
    j_all = np.array([r[5] for r in rows])
    print("\n=== GLOBAL ===")
    print(f"Images évaluées      : {len(rows)}")
    print(f"Détection réussie    : {len(ok_rows)}/{len(rows)} ({100 * len(ok_rows) / len(rows):.1f} %)")
    print(f"Jaccard moyen        : {j_all.mean():.4f}  (échecs comptés à 0)")
    print(f"Succès (J >= 0,9)    : {(j_all >= 0.9).mean() * 100:.1f} %")
    if ok_rows:
        e = np.array([r[3] for r in ok_rows])
        print(f"Erreur coins         : moyenne {e.mean():.1f} px  médiane {np.median(e):.1f} px  "
              f"({np.mean([r[4] for r in ok_rows]):.2f} % diag.)")
        m = {k: sum(r[2] == k for r in ok_rows) for k in sorted({r[2] for r in ok_rows})}
        print(f"Méthode              : {m}")
    return 1 if had_video_error else 0


if __name__ == "__main__":
    sys.exit(main())
