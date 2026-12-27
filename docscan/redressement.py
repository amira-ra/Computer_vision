"""Proportions réelles de la page et transformation de perspective."""
import cv2
import numpy as np

FORMATS = {"a4": 210 / 297, "lettre": 8.5 / 11}


def rapport_largeur_hauteur(quad, taille_image):
    """Estime largeur/hauteur de la page à partir de la perspective (Zhang et He, 2007).

    On suppose des pixels carrés et un centre optique au milieu de l'image. La focale
    est déduite des quatre coins ; si la vue est presque frontale, elle est mal
    déterminée et reste bornée à des valeurs usuelles d'appareil photo.
    """
    largeur, hauteur = taille_image
    grand = float(max(largeur, hauteur))
    pts = (np.asarray(quad, float).reshape(4, 2) - [largeur / 2, hauteur / 2]) / grand
    hg, hd, bd, bg = np.c_[pts, np.ones(4)]

    def det(a, b, c):
        return float(np.dot(np.cross(a, b), c))

    d2, d3 = det(hd, bd, bg), det(bg, bd, hd)
    if min(abs(d2), abs(d3)) < 1e-9:
        raise ValueError("quadrilatère dégénéré")
    n2 = det(hg, bd, bg) / d2 * hd - hg
    n3 = det(hg, bd, hd) / d3 * bg - hg
    produit = n2[2] * n3[2]
    focale2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / produit if abs(produit) > 1e-4 else 1.0
    focale2 = float(np.clip(focale2, 0.75 ** 2, 1.5 ** 2)) if focale2 > 0 else 1.0
    carre = lambda n: (n[0] ** 2 + n[1] ** 2) / focale2 + n[2] ** 2
    return float(np.sqrt(carre(n2) / carre(n3)))


def matrice_perspective(quad, taille_image=None, format_page=None):
    """Homographie 3x3 et taille de sortie.

    format_page : None (proportions estimées), « a4 », « lettre », ou « image » pour
    l'ancien calcul fondé sur la seule longueur des côtés.
    """
    quad = np.asarray(quad, "float32").reshape(4, 2)
    hg, hd, bd, bg = quad
    largeur = max(np.linalg.norm(bd - bg), np.linalg.norm(hd - hg))
    hauteur = max(np.linalg.norm(hd - bd), np.linalg.norm(hg - bg))
    if format_page != "image" and taille_image is not None:
        rapport = rapport_largeur_hauteur(quad, taille_image)
        if format_page is not None:
            page = FORMATS[format_page]
            rapport = page if rapport < 1 else 1 / page
        # Agrandit la dimension écrasée par la perspective, sans jamais réduire l'autre.
        if largeur / hauteur > rapport:
            hauteur = largeur / rapport
        else:
            largeur = hauteur * rapport
    taille = (max(2, int(round(largeur))), max(2, int(round(hauteur))))
    cible = np.float32([[0, 0], [taille[0] - 1, 0], [taille[0] - 1, taille[1] - 1], [0, taille[1] - 1]])
    return cv2.getPerspectiveTransform(quad, cible), taille
