#!/usr/bin/env python3
"""
Sujet 11 : Document Perspective Correction (Image)

Pipeline complet :
  1. Prétraitement      : niveaux de gris, flou gaussien, filtre de Canny
  2. Extraction         : transformée de Hough (lignes) + plus grand contour à 4 coins
  3. "Apprentissage"    : calcul de la matrice de perspective (getPerspectiveTransform)
  4. Inférence          : redressement à plat avec warpPerspective

Le détecteur par défaut (« v2 », paquet docscan) assemble des candidats issus des contours,
des zones claires et des droites de Hough, puis les note dans l'image. L'ancien détecteur
(« v1 ») reste disponible pour comparaison.

Usage :
    python document_perspective_correction.py image.jpg [-o sortie/]
    python document_perspective_correction.py dossier_images/ [-o sortie/]
    python document_perspective_correction.py --demo [-o sortie/]
    options : --moteur v1|v2   --format auto|a4|lettre
"""
import argparse
import os
import sys

import cv2
import numpy as np

from docscan.detection import SEUIL_REFUS, detecter
from docscan.redressement import matrice_perspective


def _normalize_image(image):
    """Valide une image OpenCV et la normalise en BGR uint8."""
    if image is None:
        raise ValueError("image absente (None)")
    if not isinstance(image, np.ndarray):
        raise ValueError("l'image doit être un tableau NumPy")
    if image.ndim not in (2, 3):
        raise ValueError("format d'image invalide : dimensions attendues 2 ou 3")
    if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image vide")
    if image.dtype != np.uint8:
        raise ValueError("l'image doit être de type uint8")

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.shape[2] != 3:
        raise ValueError("format d'image invalide : 1, 3 ou 4 canaux attendus")
    return image


# ---------------------------------------------------------------------------
# 1. Prétraitement
# ---------------------------------------------------------------------------
def preprocess(image, max_side=1000):
    """Redimensionne (pour la vitesse), lisse et détecte les contours (Canny).

    Retourne (image_redimensionnée, facteur_d_échelle, gris, contours_canny).
    """
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Seuils de Canny adaptatifs (méthode de la médiane)
    med = np.median(blur)
    low = int(max(0, 0.66 * med))
    high = int(min(255, 1.33 * med))
    if high - low < 30:  # fond très uniforme : garde un écart minimal
        low, high = 50, 150
    edges = cv2.Canny(blur, low, high)

    # Fermeture morphologique pour refermer les petites coupures du contour
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    return small, scale, gray, edges


def alternative_edge_maps(small, gray):
    """Cartes de contours de secours pour les documents peu contrastés.

    - Canny à seuils bas sur image égalisée (CLAHE)
    - segmentation couleur : distance Lab au fond (médiane de l'image) + Otsu,
      dont on prend la frontière (même rôle qu'un contour de Canny)
    """
    maps = []
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    g = cv2.GaussianBlur(clahe.apply(gray), (5, 5), 0)
    e = cv2.Canny(g, 20, 60)
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=2)
    maps.append(("canny_bas", e))

    lab = cv2.cvtColor(cv2.GaussianBlur(small, (7, 7), 0), cv2.COLOR_BGR2LAB).astype("float32")
    bg = np.median(lab.reshape(-1, 3), axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    _, mask = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    maps.append(("couleur", cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))))
    return maps


# ---------------------------------------------------------------------------
# 2. Extraction de caractéristiques
# ---------------------------------------------------------------------------
def detect_hough_lines(edges, min_len_ratio=0.10):
    """Transformée de Hough probabiliste : segments de droite du document."""
    h, w = edges.shape
    min_len = int(min(h, w) * min_len_ratio)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=80,
                            minLineLength=min_len, maxLineGap=20)
    if lines is None:
        return []
    # OpenCV 4.x renvoie (N,1,4), OpenCV 5.x renvoie (N,4) : on normalise
    return [tuple(int(v) for v in l) for l in np.asarray(lines).reshape(-1, 4)]


def order_points(pts):
    """Ordonne 4 points : haut-gauche, haut-droit, bas-droit, bas-gauche."""
    pts = np.asarray(pts, dtype="float32")
    if pts.size != 8:
        raise ValueError("exactly four 2D points are required")
    pts = pts.reshape(4, 2)
    if not np.isfinite(pts).all():
        raise ValueError("points must contain only finite coordinates")
    if len(np.unique(pts, axis=0)) != 4:
        raise ValueError("quadrilateral points must be distinct")

    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    start = min(range(4), key=lambda i: (ordered[i, 0] + ordered[i, 1],
                                         ordered[i, 1], ordered[i, 0]))
    return np.roll(ordered, -start, axis=0).astype("float32")


def _valid_quad(quad, shape, min_area_ratio, max_area_ratio=0.85):
    """Vérifie la géométrie d'un quadrilatère, y compris en forte perspective."""
    h, w = shape
    quad = np.asarray(quad, dtype="float32")
    if quad.size != 8:
        return False
    quad = quad.reshape(4, 2)
    if not np.isfinite(quad).all() or len(np.unique(quad, axis=0)) != 4:
        return False
    contour = quad.reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        return False

    area = cv2.contourArea(contour)
    if not (min_area_ratio * h * w <= area <= max_area_ratio * h * w):
        return False
    side_min = max(2.0, 0.015 * min(h, w))
    side_lengths = []
    angles = []
    for i in range(4):
        a, b, c = quad[i - 1], quad[i], quad[(i + 1) % 4]
        v1, v2 = a - b, c - b
        len1, len2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if len1 < side_min or len2 < side_min:
            return False
        cosine = np.dot(v1, v2) / (len1 * len2)
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
        side_lengths.append(len1)

    if min(angles) < 15 or max(angles) > 165:
        return False
    if min(side_lengths[0], side_lengths[2]) / max(side_lengths[0], side_lengths[2]) < 0.08:
        return False
    if min(side_lengths[1], side_lengths[3]) / max(side_lengths[1], side_lengths[3]) < 0.08:
        return False
    return True


def _quad_score(quad, shape, contour_area=None):
    """Classe les candidats en combinant taille, convexité visuelle et côtés."""
    h, w = shape
    quad = np.asarray(quad, dtype="float32").reshape(4, 2)
    area = cv2.contourArea(quad.reshape(-1, 1, 2))
    area_ratio = area / (h * w)
    if area_ratio <= 0:
        return 0.0

    # A page candidate should be neither a tiny text block nor an image-sized
    # background boundary. This is a soft preference, not a rejection threshold.
    area_score = np.exp(-0.5 * (np.log(area_ratio / 0.12) / 0.9) ** 2)
    side_vectors = np.roll(quad, -1, axis=0) - quad
    side_lengths = np.linalg.norm(side_vectors, axis=1)
    angles = []
    for i in range(4):
        a, b, c = quad[i - 1], quad[i], quad[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    angle_score = np.exp(-np.mean(np.abs(np.asarray(angles) - 90)) / 90)
    parallel_scores = []
    for i, j in ((0, 2), (1, 3)):
        cosine = np.dot(side_vectors[i], side_vectors[j]) / (side_lengths[i] * side_lengths[j] + 1e-9)
        parallel_scores.append(abs(cosine))
    parallel_score = np.exp(-2 * (1 - np.mean(parallel_scores)))
    balance = min(side_lengths[0], side_lengths[2]) / max(side_lengths[0], side_lengths[2])
    balance *= min(side_lengths[1], side_lengths[3]) / max(side_lengths[1], side_lengths[3])
    side_score = np.sqrt(balance)

    margin = min(float(np.min(quad[:, 0])), float(np.min(quad[:, 1])),
                 float(w - 1 - np.max(quad[:, 0])), float(h - 1 - np.max(quad[:, 1])))
    border_score = 0.75 + 0.25 * np.clip(margin / (0.02 * min(h, w)), 0, 1)
    fill_score = 1.0
    if contour_area is not None:
        fill_score = 0.8 + 0.2 * np.clip(contour_area / area, 0, 1)
    return float(area_score * angle_score * parallel_score * side_score * border_score * fill_score)


def _edge_distance_map(edges):
    edge_background = np.where(edges > 0, 0, 1).astype("uint8")
    return cv2.distanceTransform(edge_background, cv2.DIST_L2, 3)


def _quad_side_support(quad, edge_distance, radius=2.0):
    quad = np.asarray(quad, dtype="float32").reshape(4, 2)
    h, w = edge_distance.shape
    side_coverages = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        sample_count = max(20, int(np.linalg.norm(end - start) / 4))
        positions = np.linspace(0.05, 0.95, sample_count)
        points = start[None, :] * (1 - positions[:, None]) + end[None, :] * positions[:, None]
        x = np.clip(np.rint(points[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.rint(points[:, 1]).astype(int), 0, h - 1)
        side_coverages.append(float(np.mean(edge_distance[y, x] <= radius)))
    return float(np.prod(np.maximum(side_coverages, 0.001)) ** 0.25)


def _quad_selection_score(quad, shape, edge_distance, contour_area=None):
    geometry_score = _quad_score(quad, shape, contour_area)
    support_score = _quad_side_support(quad, edge_distance)
    return geometry_score * (0.4 + 0.6 * support_score)


def _quad_iou(first, second):
    first = np.asarray(first, dtype="float32").reshape(-1, 1, 2)
    second = np.asarray(second, dtype="float32").reshape(-1, 1, 2)
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = cv2.contourArea(first) + cv2.contourArea(second) - intersection
    return float(intersection / union) if union > 0 else 0.0


def find_document_quad(edges, min_area_ratio=0.02, edge_distance=None):
    """Retourne le meilleur candidat convexe parmi les grands contours."""
    h, w = edges.shape
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]
    polygon_candidates = []
    for c in contours:
        if cv2.contourArea(c) < min_area_ratio * h * w:
            break
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                try:
                    q = order_points(approx)
                except ValueError:
                    continue
                if _valid_quad(q, (h, w), min_area_ratio):
                    polygon_candidates.append((q, cv2.contourArea(c)))

    candidates = polygon_candidates
    if not candidates:
        # Repli : rectangles orientés minimaux uniquement si aucune
        # approximation polygonale valide n'a été trouvée.
        for c in contours:
            if cv2.contourArea(c) < min_area_ratio * h * w:
                break
            hull = cv2.convexHull(c)
            rect = cv2.boxPoints(cv2.minAreaRect(hull))
            try:
                q = order_points(rect)
            except ValueError:
                continue
            if _valid_quad(q, (h, w), min_area_ratio):
                candidates.append((q, cv2.contourArea(c)))

    if candidates and edge_distance is None:
        edge_distance = _edge_distance_map(edges)

    unique_candidates = []
    for quad, contour_area in candidates:
        if any(np.mean(np.linalg.norm(quad - prior, axis=1)) < 3
               for prior, _ in unique_candidates):
            continue
        unique_candidates.append((quad, contour_area))

    best_quad, best_score = None, -1.0
    for quad, contour_area in unique_candidates:
        score = _quad_selection_score(quad, (h, w), edge_distance, contour_area)
        if score > best_score:
            best_quad, best_score = quad, score
    return best_quad


def _line_angle(line):
    x1, y1, x2, y2 = line
    return np.arctan2(y2 - y1, x2 - x1) % np.pi


def _line_length(line):
    return float(np.hypot(line[2] - line[0], line[3] - line[1]))


def _line_pair_distance(first, second):
    a = np.array([first[0], first[1]], dtype="float32")
    b = np.array([first[2], first[3]], dtype="float32")
    c = np.array([second[0], second[1]], dtype="float32")
    direction = b - a
    norm = np.linalg.norm(direction)
    offset = c - a
    cross = direction[0] * offset[1] - direction[1] * offset[0]
    return abs(float(cross)) / norm if norm else 0.0


def _line_intersection(l1, l2):
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return px, py


def quad_from_hough(lines, shape):
    """Repli Hough : essaie des paires de côtés cohérentes et les valide."""
    h, w = shape
    min_length = 0.08 * min(h, w)
    filtered = sorted((tuple(int(v) for v in line) for line in lines
                       if _line_length(line) >= min_length),
                      key=_line_length, reverse=True)
    unique = []
    for line in filtered:
        angle = _line_angle(line)
        midpoint = np.array([(line[0] + line[2]) / 2, (line[1] + line[3]) / 2])
        duplicate = False
        for prior in unique:
            angle_delta = abs(angle - _line_angle(prior))
            angle_delta = min(angle_delta, np.pi - angle_delta)
            prior_midpoint = np.array([(prior[0] + prior[2]) / 2,
                                       (prior[1] + prior[3]) / 2])
            if (angle_delta < np.radians(4) and
                    np.linalg.norm(midpoint - prior_midpoint) < 0.015 * min(h, w)):
                duplicate = True
                break
        if not duplicate:
            unique.append(line)
        if len(unique) == 32:
            break

    pairs = []
    min_separation = 0.05 * min(h, w)
    for i, first in enumerate(unique):
        for second in unique[i + 1:]:
            angle_delta = abs(_line_angle(first) - _line_angle(second))
            angle_delta = min(angle_delta, np.pi - angle_delta)
            if angle_delta > np.radians(20):
                continue
            separation = _line_pair_distance(first, second)
            if separation < min_separation:
                continue
            score = np.sqrt(_line_length(first) * _line_length(second))
            pairs.append((first, second, _line_angle(first), score))

    best_quad, best_score = None, -1.0
    for i, (a1, a2, angle_a, length_a) in enumerate(pairs):
        for b1, b2, angle_b, length_b in pairs[i + 1:]:
            angle_delta = abs(angle_a - angle_b)
            angle_delta = min(angle_delta, np.pi - angle_delta)
            if not np.radians(45) <= angle_delta <= np.radians(135):
                continue
            if len({a1, a2, b1, b2}) != 4:
                continue
            corners = [_line_intersection(first, second) for first, second in
                       ((a1, b1), (a1, b2), (a2, b2), (a2, b1))]
            if any(corner is None for corner in corners):
                continue
            try:
                quad = order_points(corners)
            except ValueError:
                continue
            if not _valid_quad(quad, (h, w), 0.02, max_area_ratio=0.98):
                continue
            if not np.all((quad[:, 0] > -0.05 * w) & (quad[:, 0] < 1.05 * w) &
                          (quad[:, 1] > -0.05 * h) & (quad[:, 1] < 1.05 * h)):
                continue
            line_score = min(1.0, np.sqrt(length_a * length_b) / (0.6 * min(h, w)))
            score = _quad_score(quad, (h, w)) * line_score
            if score > best_score:
                best_quad, best_score = quad, score
    return best_quad


# ---------------------------------------------------------------------------
# 3. Calcul de la transformation  /  4. Redressement
# ---------------------------------------------------------------------------
def compute_perspective_matrix(quad):
    """Calcule la matrice d'homographie 3x3 et la taille de sortie."""
    tl, tr, br, bl = quad
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                   dtype="float32")
    M = cv2.getPerspectiveTransform(quad, dst)
    return M, (width, height)


def _correct_perspective_v1(image):
    """Ancien pipeline, conservé à l'identique pour les comparaisons."""
    image = _normalize_image(image)
    small, _, gray, edges = preprocess(image)
    shape = edges.shape

    edge_maps = [("contour", edges)] + alternative_edge_maps(small, gray)
    candidates = []
    for name, edge_map in edge_maps:
        edge_distance = _edge_distance_map(edge_map)
        candidate = find_document_quad(edge_map, edge_distance=edge_distance)
        if candidate is not None:
            score = _quad_selection_score(candidate, shape, edge_distance)
            candidates.append((score, name, candidate, edge_map, edge_distance))

    quad = None
    method = "contour"
    if candidates:
        primary = candidates[0]
        alternatives = candidates[1:]
        if not alternatives:
            selected = primary
        else:
            best_alternative = max(alternatives, key=lambda candidate: candidate[0])
            selected = (best_alternative if best_alternative[0] > primary[0] + 0.25
                        else primary)
        _, method, quad, edges, edge_distance = selected
        lines = detect_hough_lines(edges)
        area_ratio = cv2.contourArea(quad.reshape(-1, 1, 2)) / (shape[0] * shape[1])
        if selected[0] < 0.55 and area_ratio < 0.08:
            hough_quad = quad_from_hough(lines, shape)
            if hough_quad is not None:
                hough_score = _quad_selection_score(hough_quad, shape, edge_distance)
                if (hough_score > selected[0] + 0.30 and
                        _quad_iou(quad, hough_quad) < 0.80):
                    quad = hough_quad
                    method = "hough"
    else:
        hough_candidates = []
        for name, edge_map in edge_maps:
            lines_for_map = detect_hough_lines(edge_map)
            candidate = quad_from_hough(lines_for_map, shape)
            if candidate is not None:
                hough_candidates.append((_quad_score(candidate, shape), name,
                                         candidate, edge_map, lines_for_map))
        if hough_candidates:
            _, method, quad, edges, lines = max(hough_candidates,
                                                 key=lambda candidate: candidate[0])
            method = "hough"
        else:
            lines = detect_hough_lines(edges)
            return {"ok": False, "small": small, "edges": edges, "lines": lines}

    # Remet les coins à l'échelle de l'image d'origine pour garder la pleine résolution
    scale_xy = np.array([small.shape[1] / image.shape[1],
                         small.shape[0] / image.shape[0]], dtype="float32")
    quad_full = quad / scale_xy
    M, size = compute_perspective_matrix(quad_full)
    warped = cv2.warpPerspective(image, M, size, flags=cv2.INTER_CUBIC)
    return {"ok": True, "method": method, "small": small, "edges": edges,
            "lines": lines, "quad": quad, "matrix": M, "warped": warped}


def correct_perspective(image, moteur="v2", format_page=None, max_side=1000):
    """Pipeline complet. Retourne un dict avec toutes les étapes intermédiaires.

    Clés communes : ok, small, edges, lines ; si ok : method, quad (repère de small),
    matrix, warped. Le moteur v2 ajoute score et confidence (0 à 1), et en cas de refus
    quad_rejected, le meilleur candidat écarté.
    format_page : None (proportions estimées), « a4 » ou « lettre ».
    """
    if moteur == "v1":
        return _correct_perspective_v1(image)
    if moteur != "v2":
        raise ValueError(f"moteur inconnu : {moteur}")
    image = _normalize_image(image)
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    dims = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(image, dims, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    if min(dims) < 32:   # trop petit pour contenir une page mesurable
        return {"ok": False, "small": small, "edges": np.zeros(dims[::-1], np.uint8), "lines": [],
                "score": float("-inf"), "confidence": 0.0}
    quad, score, method, edges = detecter(small)
    res = {"ok": False, "small": small, "edges": edges, "lines": detect_hough_lines(edges), "score": score,
           "confidence": 0.0 if quad is None else float(1 / (1 + np.exp(SEUIL_REFUS - score)))}
    if quad is None or score < SEUIL_REFUS:
        if quad is not None:
            res["quad_rejected"] = quad
        return res
    quad_full = (quad / np.array([dims[0] / w, dims[1] / h], dtype="float32")).astype("float32")
    M, size = matrice_perspective(quad_full, (w, h), format_page)
    res.update(ok=True, method=method, quad=quad, matrix=M,
               warped=cv2.warpPerspective(image, M, size, flags=cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_REPLICATE))
    return res


# ---------------------------------------------------------------------------
# Visualisation, démo et CLI
# ---------------------------------------------------------------------------
def make_debug_panel(image, res):
    """Mosaïque : original+détection | contours Canny + Hough | résultat."""
    small = res["small"]
    h = 400

    def fit(img):
        r = h / img.shape[0]
        return cv2.resize(img, (max(1, int(img.shape[1] * r)), h))

    a = small.copy()
    if res["ok"]:
        cv2.polylines(a, [res["quad"].astype(np.int32)], True, (0, 255, 0), 3)
        for p in res["quad"]:
            cv2.circle(a, tuple(int(v) for v in p), 8, (0, 0, 255), -1)

    b = cv2.cvtColor(res["edges"], cv2.COLOR_GRAY2BGR)
    for x1, y1, x2, y2 in res["lines"]:
        cv2.line(b, (x1, y1), (x2, y2), (0, 165, 255), 2)

    panels = [fit(a), fit(b)]
    if res["ok"]:
        panels.append(fit(res["warped"]))
    return cv2.hconcat(panels)


def make_synthetic_document(w=600, h=800):
    """Document factice (texte, lignes, cadre) sur fond blanc."""
    doc = np.full((h, w, 3), 252, np.uint8)
    cv2.rectangle(doc, (0, 0), (w - 1, h - 1), (60, 60, 60), 6)
    cv2.putText(doc, "FACTURE N 2026-117", (50, 90), cv2.FONT_HERSHEY_DUPLEX, 1.1, (20, 20, 20), 2)
    rng = np.random.default_rng(0)
    for i in range(18):
        y = 170 + i * 33
        cv2.line(doc, (50, y), (50 + int(rng.integers(300, 500)), y), (90, 90, 90), 3)
    cv2.circle(doc, (w - 110, h - 110), 45, (30, 30, 180), 4)
    return doc


def make_demo_images():
    """Trois photos synthétiques avec perspectives/fonds différents."""
    doc = make_synthetic_document()
    h, w = doc.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    cfgs = [
        ("demo1_table_bois", np.float32([[160, 120], [820, 190], [740, 880], [90, 760]]), (70, 110, 150)),
        ("demo2_fort_angle", np.float32([[260, 140], [760, 100], [880, 900], [120, 820]]), (60, 60, 60)),
        ("demo3_rotation", np.float32([[200, 260], [800, 140], [900, 780], [120, 860]]), (150, 140, 120)),
    ]
    out = []
    for name, dst, bg in cfgs:
        canvas = np.full((1000, 1000, 3), bg, np.uint8)
        noise = np.random.default_rng(1).normal(0, 6, canvas.shape)
        canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(doc, M, (1000, 1000), borderMode=cv2.BORDER_TRANSPARENT, dst=canvas)
        out.append((name, warped))
    return out


def process(name, image, outdir, moteur="v2", format_page=None):
    res = correct_perspective(image, moteur, format_page)
    if not res["ok"]:
        print(f"[ECHEC] {name} : aucun document détecté")
        return False
    outputs = (
        (f"{name}_input.jpg", image),
        (f"{name}_corrige.jpg", res["warped"]),
        (f"{name}_etapes.jpg", make_debug_panel(image, res)),
    )
    for filename, output in outputs:
        path = os.path.join(outdir, filename)
        if not cv2.imwrite(path, output):
            print(f"[ERREUR] {name} : impossible d'enregistrer {path}")
            return False
    print(f"[OK]    {name} : méthode={res['method']}, sortie={res['warped'].shape[1]}x{res['warped'].shape[0]}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="image ou dossier d'images")
    ap.add_argument("-o", "--output", default="resultats", help="dossier de sortie")
    ap.add_argument("--demo", action="store_true", help="utilise des images synthétiques")
    ap.add_argument("--moteur", choices=("v2", "v1"), default="v2", help="détecteur (v1 : ancienne version)")
    ap.add_argument("--format", choices=("auto", "a4", "lettre"), default="auto",
                    help="proportions de la page redressée")
    args = ap.parse_args()

    items = []
    if args.demo:
        items = make_demo_images()
    elif args.input:
        if not os.path.exists(args.input):
            print(f"[ERREUR] chemin introuvable : {args.input}", file=sys.stderr)
            return 1
        paths = ([os.path.join(args.input, f) for f in sorted(os.listdir(args.input))]
                 if os.path.isdir(args.input) else [args.input])
        for p in paths:
            if not p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
                print(f"[ERREUR] format d'image non pris en charge : {p}", file=sys.stderr)
                continue
            img = cv2.imread(p)
            if img is None:
                print(f"[ERREUR] impossible de lire l'image : {p}", file=sys.stderr)
                continue
            try:
                img = _normalize_image(img)
            except ValueError as exc:
                print(f"[ERREUR] image invalide {p} : {exc}", file=sys.stderr)
                continue
            items.append((os.path.splitext(os.path.basename(p))[0], img))
    else:
        ap.error("fournir une image/dossier ou --demo")

    vus = {}
    for i, (nom, img) in enumerate(items):   # a.jpg et a.png ne doivent pas s'écraser
        vus[nom] = vus.get(nom, 0) + 1
        if vus[nom] > 1:
            items[i] = (f"{nom}_{vus[nom]}", img)

    if not items:
        print("[ERREUR] aucune image valide à traiter", file=sys.stderr)
        return 1

    os.makedirs(args.output, exist_ok=True)
    ok = sum(process(n, im, args.output, args.moteur,
                     None if args.format == "auto" else args.format) for n, im in items)
    print(f"\n{ok}/{len(items)} documents redressés -> {args.output}/")
    return 0 if ok == len(items) else 1


if __name__ == "__main__":
    sys.exit(main())
