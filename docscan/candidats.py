"""Génération de quadrilatères candidats : contours nettoyés, zones claires, lignes de Hough."""
import cv2
import numpy as np

from .geometrie import intersection_droites


def _noyau(taille, forme=cv2.MORPH_RECT):
    return cv2.getStructuringElement(forme, (taille, taille))


def quad_depuis_enveloppe(contour):
    """Réduit l'enveloppe convexe d'une région à quatre sommets."""
    enveloppe = cv2.convexHull(contour)
    perimetre = cv2.arcLength(enveloppe, True)
    for eps in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07):
        approx = cv2.approxPolyDP(enveloppe, eps * perimetre, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype("float32")
        if len(approx) < 4:
            break
    return None


def _quads_du_masque(masque, aire_min):
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= aire_min]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    return [q for q in map(quad_depuis_enveloppe, contours) if q is not None]


def _remplir(masque):
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    plein = np.zeros_like(masque)
    cv2.drawContours(plein, contours, -1, 255, -1)
    return plein


def candidats_contours(cartes, ouvertures=(0, 7, 15)):
    """Régions pleines de chaque carte ; l'ouverture coupe les filaments de bruit."""
    resultat = []
    for carte in cartes:
        aire_min = 0.02 * carte.size
        plein = _remplir(carte)
        for taille in ouvertures:
            masque = cv2.morphologyEx(plein, cv2.MORPH_OPEN, _noyau(taille)) if taille else plein
            resultat += _quads_du_masque(masque, aire_min)
    return resultat


def candidats_zones_claires(clarte):
    """Le papier est souvent plus clair que son voisinage : seuils globaux et locaux."""
    lisse = cv2.medianBlur(clarte, 5)
    masques = []
    for centile in (60, 72, 82, 90):
        masques.append((lisse > np.percentile(lisse, centile)).astype("uint8") * 255)
    otsu, _ = cv2.threshold(lisse, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masques.append((lisse > otsu).astype("uint8") * 255)
    fond = cv2.resize(cv2.blur(cv2.resize(lisse, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
                               (91, 91)), lisse.shape[::-1])
    masques.append((lisse.astype("int16") > fond.astype("int16") + 6).astype("uint8") * 255)
    resultat = []
    for masque in masques:
        masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, _noyau(9))
        masque = cv2.morphologyEx(_remplir(masque), cv2.MORPH_OPEN, _noyau(15))
        resultat += _quads_du_masque(masque, 0.02 * masque.size)
    return resultat


def segments_hough(carte_fine, longueur_min):
    lignes = cv2.HoughLinesP(carte_fine, 1, np.pi / 360, threshold=35,
                             minLineLength=longueur_min, maxLineGap=8)
    return (np.zeros((0, 4), "float32") if lignes is None
            else np.asarray(lignes, "float32").reshape(-1, 4))


def fusionner_segments(segments, maximum=28, angle_max=2.5, ecart_max=3.0):
    """Regroupe les segments alignés ; renvoie (points, directions, longueurs cumulées)."""
    if len(segments) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    a, b = segments[:, :2], segments[:, 2:]
    longueur = np.linalg.norm(b - a, axis=1)
    ordre = np.argsort(-longueur)[:400]
    a, b, longueur = a[ordre], b[ordre], longueur[ordre]
    direction, milieu = (b - a) / longueur[:, None], (a + b) / 2
    libre = np.ones(len(a), bool)
    groupes = []
    for i in range(len(a)):
        if not libre[i]:
            continue
        normale = np.array([-direction[i, 1], direction[i, 0]])
        proche = libre & (np.abs(direction @ direction[i]) > np.cos(np.radians(angle_max)))
        proche &= np.maximum(np.abs((a - milieu[i]) @ normale), np.abs((b - milieu[i]) @ normale)) < ecart_max
        libre &= ~proche
        points = np.concatenate([a[proche], b[proche]])
        # Longueur couverte : union des segments projetés, pour ne pas compter les doublons.
        t = np.sort(np.stack([(a[proche] - milieu[i]) @ direction[i],
                              (b[proche] - milieu[i]) @ direction[i]], 1), axis=1)
        t, couvert, fin = t[np.argsort(t[:, 0])], 0.0, -np.inf
        for debut, bout in t:
            couvert += max(0.0, bout - max(debut, fin))
            fin = max(fin, bout)
        vx, vy, x0, y0 = cv2.fitLine(points.astype("float32"), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        groupes.append((couvert, x0, y0, vx, vy))
    groupes = np.array(sorted(groupes, reverse=True)[:maximum])
    return groupes[:, 1:3], groupes[:, 3:5], groupes[:, 0]


def candidats_lignes(cartes_fines, forme):
    """Assemble quatre droites, même si chaque côté n'est visible qu'en partie."""
    h, w = forme
    lots = []
    for carte in cartes_fines:
        p, d, _ = fusionner_segments(segments_hough(carte, int(0.05 * min(h, w))))
        n = len(p)
        if n < 4:
            continue
        i, j = np.triu_indices(n, 1)
        ecart = np.degrees(np.arccos(np.clip(np.abs((d[i] * d[j]).sum(1)), 0, 1)))
        normale = np.stack([-d[i][:, 1], d[i][:, 0]], 1)
        distance = np.abs(((p[j] - p[i]) * normale).sum(1))
        garde = (ecart < 30) & (distance > 0.08 * min(h, w))
        i, j = i[garde], j[garde]
        if len(i) < 2:
            continue
        a, b = np.triu_indices(len(i), 1)
        croise = np.degrees(np.arccos(np.clip(np.abs((d[i[a]] * d[i[b]]).sum(1)), 0, 1)))
        distinct = (i[a] != i[b]) & (i[a] != j[b]) & (j[a] != i[b]) & (j[a] != j[b])
        a, b = a[(croise > 45) & distinct], b[(croise > 45) & distinct]
        a1, a2, b1, b2 = i[a], j[a], i[b], j[b]
        coins = [intersection_droites(p[x], d[x], p[y], d[y])
                 for x, y in ((a1, b1), (a1, b2), (a2, b2), (a2, b1))]
        lots.append(np.stack(coins, 1))
    return np.concatenate(lots).astype("float32") if lots else np.zeros((0, 4, 2), "float32")
