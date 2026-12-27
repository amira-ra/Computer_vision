"""Score commun à tous les candidats, mesuré dans l'image et non dans une carte de contours."""
import cv2
import numpy as np

from .geometrie import aires, angles_internes


class Mesures:
    """Clarté lissée, gradients et niveau de bruit d'une image réduite."""

    def __init__(self, small):
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
        self.lab = lab.astype("float32")
        self.clarte = self.lab[..., 0]
        self.clarte_mediane = float(np.median(self.clarte))
        self.gx = cv2.Sobel(self.clarte, cv2.CV_32F, 1, 0, ksize=3) / 8
        self.gy = cv2.Sobel(self.clarte, cv2.CV_32F, 0, 1, ksize=3) / 8
        self.module = np.hypot(self.gx, self.gy)
        self.seuil = float(np.clip(3.0 * np.median(self.module), 1.0, 4.0))
        self.forme = self.clarte.shape

    def lire(self, champ, x, y):
        h, w = self.forme
        return champ[np.clip(np.rint(y), 0, h - 1).astype("int32"), np.clip(np.rint(x), 0, w - 1).astype("int32")]


def echantillons(quads, nombre, positions=None):
    """Points le long des côtés et normales sortantes : (N, 4, K, 2) et (N, 4, 2)."""
    if positions is None:
        positions = np.linspace(0.04, 0.96, nombre)
    t = np.asarray(positions, dtype="float32")[None, None, :, None]
    fin = np.roll(quads, -1, axis=1)
    points = quads[:, :, None] * (1 - t) + fin[:, :, None] * t
    cote = fin - quads
    cote = cote / (np.linalg.norm(cote, axis=2, keepdims=True) + 1e-9)
    return points, np.stack([cote[..., 1], -cote[..., 0]], -1)   # sens horaire, y vers le bas


def _bord_present(points, normales, mesures):
    """Vrai là où la clarté augmente nettement vers l'intérieur, à 2 px près."""
    n = normales[:, :, None]
    meilleur = np.full(points.shape[:3], -np.inf, "float32")
    for decalage in (-2, -1, 0, 1, 2):
        q = points + decalage * n
        entrant = -(mesures.lire(mesures.gx, q[..., 0], q[..., 1]) * n[..., 0] +
                    mesures.lire(mesures.gy, q[..., 0], q[..., 1]) * n[..., 1])
        np.maximum(meilleur, entrant, out=meilleur)
    return meilleur > mesures.seuil


def caracteristiques(quads, mesures, nombre=24):
    """Indices par candidat : support des côtés, contraste, continuité, forme, taille."""
    h, w = mesures.forme
    points, normales = echantillons(quads, nombre)
    n = normales[:, :, None]
    couverture = _bord_present(points, normales, mesures).mean(axis=2)
    # Un vrai côté s'arrête au coin ; s'il continue, le quadrilatère coupe la page.
    prolonge = []
    for positions in (np.linspace(-0.28, -0.05, 8), np.linspace(1.05, 1.28, 8)):
        suite, _ = echantillons(quads, 8, positions)
        dedans_image = ((suite[..., 0] >= 0) & (suite[..., 0] < w) &
                        (suite[..., 1] >= 0) & (suite[..., 1] < h))
        prolonge.append((_bord_present(suite, normales, mesures) & dedans_image).mean(axis=2))
    prolonge = np.sort(np.concatenate(prolonge, axis=1), axis=1)
    marge = 0.012 * max(h, w)
    dedans, dehors = points - marge * n, points + marge * n
    ecart = (mesures.lire(mesures.clarte, dedans[..., 0], dedans[..., 1]) -
             mesures.lire(mesures.clarte, dehors[..., 0], dehors[..., 1]))
    plus_clair = (ecart > 1.5 * mesures.seuil).mean(axis=2)
    # Papier : couleur claire dominante à l'intérieur (grille bilinéaire dans le quadrilatère).
    u = np.linspace(0.1, 0.9, 7, dtype="float32")
    v, u = (axe.ravel()[None, :, None] for axe in np.meshgrid(u, u, indexing="ij"))
    c = quads[:, :, None]
    grille = (c[:, 0] * (1 - u) + c[:, 1] * u) * (1 - v) + (c[:, 3] * (1 - u) + c[:, 2] * u) * v
    interieur = mesures.lire(mesures.lab, grille[..., 0], grille[..., 1])
    rang = np.argsort(interieur[..., 0], axis=1)
    clairs = np.take_along_axis(interieur, rang[:, 20:44, None], axis=1)
    papier = clairs.mean(axis=1)
    # Hors de la page, la couleur du papier doit disparaître : écarte les blocs internes.
    ruptures = []
    for facteur in (1.0, 2.2, 3.5):
        q = points + facteur * marge * n
        distance = np.linalg.norm(mesures.lire(mesures.lab, q[..., 0], q[..., 1])
                                  - papier[:, None, None], axis=3)
        ruptures.append(np.tanh(np.median(distance, axis=2) / 12))
    rupture = np.min(ruptures, axis=0)
    encre = mesures.lire(mesures.module, grille[..., 0], grille[..., 1]) > 2 * mesures.seuil
    angles = angles_internes(quads)
    aire = aires(quads) / (h * w)
    return {
        "support": np.exp(np.log(np.maximum(couverture, 0.02)).mean(axis=1)),
        "contraste": plus_clair.mean(axis=1),
        "rupture": rupture.mean(axis=1),
        "clarte": (papier[:, 0] - mesures.clarte_mediane) / 50,
        "encre": encre.mean(axis=1),
        "angles": np.abs(angles - 90).mean(axis=1) / 45,
        "log_aire": np.log(aire),
        "prolongement": prolonge.mean(axis=1),
        "double_prolongement": prolonge[:, -2],
    }


# Poids d'un modèle linéaire (régression logistique « par liste ») ajusté sur la partition
# « dev » synthétique et une image sur six de sampleDataset. testDataset n'est pas utilisé.
POIDS = {"support": 3.6, "contraste": 4.7, "rupture": 2.3, "clarte": 0.35, "encre": 2.0,
         "angles": -4.1, "log_aire": 1.15, "prolongement": -12.0, "double_prolongement": -2.2}


def noter(quads, mesures, nombre=24):
    c = caracteristiques(quads, mesures, nombre)
    return sum(poids * c[nom] for nom, poids in POIDS.items())


def preselection(quads, mesures, maximum=300):
    """Écarte à faible coût les quadrilatères sans bords, avant la notation complète."""
    if len(quads) <= maximum:
        return np.arange(len(quads))
    points, normales = echantillons(quads, 10)
    couverture = _bord_present(points, normales, mesures).mean(axis=2)
    return np.argsort(-(couverture.mean(axis=1) + 0.5 * couverture.min(axis=1)), kind="stable")[:maximum]
