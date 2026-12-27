"""Géométrie des quadrilatères, calculée par lots de forme (N, 4, 2)."""
import cv2
import numpy as np


def ordonner_lot(quads):
    """Ordonne chaque quadrilatère dans le sens horaire, départ au plus petit x + y."""
    quads = np.asarray(quads, dtype="float32").reshape(-1, 4, 2)
    ecart = quads - quads.mean(axis=1, keepdims=True)
    ordre = np.argsort(np.arctan2(ecart[..., 1], ecart[..., 0]), axis=1)
    quads = np.take_along_axis(quads, ordre[..., None], axis=1)
    depart = np.argmin(quads.sum(axis=2), axis=1)
    rotation = (depart[:, None] + np.arange(4)) % 4
    return np.take_along_axis(quads, rotation[..., None], axis=1)


def aires(quads):
    suivant = np.roll(quads, -1, axis=1)
    return 0.5 * np.abs((quads[..., 0] * suivant[..., 1] - quads[..., 1] * suivant[..., 0]).sum(axis=1))


def angles_internes(quads):
    avant, apres = np.roll(quads, 1, axis=1) - quads, np.roll(quads, -1, axis=1) - quads
    normes = np.linalg.norm(avant, axis=2) * np.linalg.norm(apres, axis=2) + 1e-9
    return np.degrees(np.arccos(np.clip((avant * apres).sum(axis=2) / normes, -1, 1)))


def masque_valides(quads, forme, aire_min=0.02, aire_max=0.98, debord=0.03):
    """Convexité, aire, angles, côtés opposés et débordement hors de l'image."""
    h, w = forme
    if len(quads) == 0:
        return np.zeros(0, bool)
    cotes = np.roll(quads, -1, axis=1) - quads
    suivants = np.roll(cotes, -1, axis=1)
    convexe = (cotes[..., 0] * suivants[..., 1] - cotes[..., 1] * suivants[..., 0] > 0).all(axis=1)
    longueurs = np.linalg.norm(cotes, axis=2)
    aire, angles = aires(quads), angles_internes(quads)
    paires = [np.minimum(longueurs[:, i], longueurs[:, i + 2]) /
              (np.maximum(longueurs[:, i], longueurs[:, i + 2]) + 1e-9) for i in (0, 1)]
    dedans = ((quads[..., 0] > -debord * w) & (quads[..., 0] < (1 + debord) * w) &
              (quads[..., 1] > -debord * h) & (quads[..., 1] < (1 + debord) * h)).all(axis=1)
    return (np.isfinite(quads).all(axis=(1, 2)) & convexe & dedans &
            (aire >= aire_min * h * w) & (aire <= aire_max * h * w) &
            (angles.min(axis=1) > 35) & (angles.max(axis=1) < 145) &
            (longueurs.min(axis=1) > 0.05 * min(h, w)) & (np.minimum(*paires) > 0.35))


def intersection_droites(p1, d1, p2, d2):
    """Intersection de droites (point, direction), par lots ; NaN si parallèles."""
    den = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    den = np.where(np.abs(den) < 1e-6, np.nan, den)
    t = ((p2[..., 0] - p1[..., 0]) * d2[..., 1] - (p2[..., 1] - p1[..., 1]) * d2[..., 0]) / den
    return p1 + t[..., None] * d1


def iou_quads(a, b):
    a = np.asarray(a, "float32").reshape(-1, 1, 2)
    b = np.asarray(b, "float32").reshape(-1, 1, 2)
    commun, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - commun
    return float(commun / union) if union > 0 else 0.0
