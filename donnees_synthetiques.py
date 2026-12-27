#!/usr/bin/env python3
"""Jeu de développement synthétique, avec coins exacts et graine fixe.

Les pages proviennent de sampleDataset (redressées avec la vérité terrain) ou sont
dessinées. Les fonds sont entièrement générés : aucune image de testDataset n'est
utilisée. Les partitions « dev » et « controle » ont des graines disjointes ;
« controle » ne sert qu'à vérifier, jamais à régler.
"""
import glob
import os

import cv2
import numpy as np

SCENES = ("simple", "bois", "blanc_sur_blanc", "table_ronde", "objets", "gros_plan")
GRAINES = {"dev": 1000, "controle": 900000}
TAILLE = (1280, 720)


def _bruit_lisse(rng, w, h, cellule):
    petit = rng.normal(0, 1, (max(2, h // cellule), max(2, w // cellule))).astype("float32")
    return cv2.resize(petit, (w, h), interpolation=cv2.INTER_CUBIC)


def pages_reelles(dataset):
    """Redresse une image nette par vidéo de sampleDataset."""
    from evaluate_smartdoc import load_gt
    pages = []
    for video in sorted(glob.glob(os.path.join(dataset, "input_sample", "*", "*.avi"))):
        nom = os.path.splitext(os.path.basename(video))[0]
        gt = glob.glob(os.path.join(dataset, "input_sample_groundtruth", "*", nom + ".gt.xml"))
        if not gt:
            continue
        coins, _ = load_gt(gt[0])
        capture, meilleure, indice = cv2.VideoCapture(video), (-1.0, None), 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            indice += 1
            if coins.get(indice) is None or indice % 10:
                continue
            matrice = cv2.getPerspectiveTransform(
                coins[indice], np.float32([[0, 0], [599, 0], [599, 848], [0, 848]]))
            page = cv2.warpPerspective(image, matrice, (600, 849))
            nettete = cv2.Laplacian(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            if nettete > meilleure[0]:
                meilleure = (nettete, page)
        capture.release()
        if meilleure[1] is not None:
            page = meilleure[1].astype("float32")
            blanc = np.percentile(page.reshape(-1, 3), 90, axis=0)
            pages.append(np.clip(page / blanc * 240, 0, 255).astype("uint8"))
    return pages


def page_dessinee(rng, w=600, h=849):
    page = np.full((h, w, 3), int(rng.integers(228, 250)), "uint8")
    y = int(rng.integers(40, 90))
    cv2.putText(page, "RAPPORT %d" % rng.integers(100, 999), (50, y),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (30, 30, 30), 2)
    y += 40
    while y < h - 60:
        genre = rng.random()
        if genre < 0.12 and y < h - 220:
            haut = int(rng.integers(80, 170))
            x = int(rng.integers(50, 200))
            couleur = tuple(int(v) for v in rng.integers(40, 210, 3))
            cv2.rectangle(page, (x, y), (x + int(rng.integers(150, 330)), y + haut), couleur,
                          -1 if rng.random() < 0.6 else 2)
            y += haut + 25
        elif genre < 0.2:
            y += 35
        else:
            x = 50
            fin = int(rng.integers(350, w - 45))
            while x < fin:
                mot = int(rng.integers(12, 55))
                cv2.line(page, (x, y), (min(fin, x + mot), y), (70, 70, 70), 4)
                x += mot + 8
            y += 17
    return page


def _fond(rng, scene, w, h):
    grille_y, grille_x = np.mgrid[0:h, 0:w].astype("float32")
    if scene == "bois":
        base = np.array([rng.uniform(95, 150), rng.uniform(135, 185), rng.uniform(170, 215)])
        angle = rng.uniform(-0.25, 0.25)
        axe = grille_y * np.cos(angle) + grille_x * np.sin(angle) + 6 * _bruit_lisse(rng, w, h, 160)
        veines = np.interp(axe.ravel(), np.arange(-600, 1600),
                           cv2.GaussianBlur(rng.normal(0, 1, (2200, 1)), (1, 5), 0).ravel()).reshape(h, w)
        fond = base + (veines * rng.uniform(5, 14))[..., None]
    elif scene in ("blanc_sur_blanc", "table_ronde"):
        base = rng.uniform(185, 222) + rng.uniform(-8, 8, 3)
        fond = np.broadcast_to(base, (h, w, 3)).astype("float32").copy()
    elif scene == "objets":
        base = rng.uniform(150, 210) + rng.uniform(-10, 10, 3)
        fond = np.broadcast_to(base, (h, w, 3)).astype("float32").copy()
    else:
        fond = np.broadcast_to(rng.uniform(40, 150, 3), (h, w, 3)).astype("float32").copy()
    fond = np.asarray(fond, "float32")
    if scene == "table_ronde" or (scene in ("bois", "blanc_sur_blanc") and rng.random() < 0.5):
        sol = np.array(rng.uniform(25, 110, 3), "float32")
        if scene == "table_ronde":
            cx, cy = w * rng.uniform(0.35, 0.65), h * rng.uniform(0.4, 0.6)
            rx, ry = w * rng.uniform(0.42, 0.62), h * rng.uniform(0.55, 0.85)
            dehors = ((grille_x - cx) / rx) ** 2 + ((grille_y - cy) / ry) ** 2 > 1
        else:
            pente = rng.uniform(-0.15, 0.15)
            dehors = grille_y + pente * grille_x < h * rng.uniform(0.02, 0.14)
        fond[dehors] = sol + 6 * _bruit_lisse(rng, w, h, 40)[dehors][:, None]
    return fond


def _objets_sur_table(rng, image, zone):
    """Souris, tasses, livres et fruits placés autour de la page."""
    h, w = image.shape[:2]
    for _ in range(int(rng.integers(4, 8))):
        for _ in range(20):
            c = (int(rng.integers(40, w - 40)), int(rng.integers(40, h - 40)))
            r = int(rng.integers(30, 85))
            if cv2.pointPolygonTest(zone.reshape(-1, 1, 2).astype("float32"), c, True) < -0.8 * r:
                break
        else:
            continue
        couleur = tuple(float(v) for v in rng.uniform(15, 235, 3))
        genre = rng.integers(0, 4)
        if genre == 0:
            cv2.ellipse(image, c, (r // 2, r), float(rng.uniform(0, 180)), 0, 360, (28, 26, 26), -1, cv2.LINE_AA)
        elif genre == 1:
            cv2.circle(image, c, r, (215, 213, 210), -1, cv2.LINE_AA)
            cv2.circle(image, c, int(r * 0.8), (120, 140, 150), -1, cv2.LINE_AA)
        elif genre == 2:
            boite = cv2.boxPoints((c, (r * 2.0, r * 2.7), float(rng.uniform(0, 90))))
            cv2.fillConvexPoly(image, boite.astype("int32"), couleur, cv2.LINE_AA)
            cv2.polylines(image, [((boite - c) * 0.7 + c).astype("int32")], True, (230, 230, 230), 3)
        else:
            cv2.circle(image, c, int(r * 0.6), (40, 120, 235), -1, cv2.LINE_AA)


def _occlusions(rng, image, quad):
    """Câble et stylos qui coupent les bords de la page."""
    h, w = image.shape[:2]
    centre = quad.mean(axis=0)
    t = np.linspace(0, 1, 60)
    p0 = np.array([-20, rng.uniform(0, h)])
    p3 = np.array([w + 20, rng.uniform(0, h)])
    milieu = centre + rng.uniform(-60, 60, 2)
    courbe = ((1 - t) ** 2)[:, None] * p0 + (2 * t * (1 - t))[:, None] * (2 * milieu - (p0 + p3) / 2) \
        + (t ** 2)[:, None] * p3
    cv2.polylines(image, [courbe.astype("int32")], False, (25, 25, 25), int(rng.integers(5, 10)), cv2.LINE_AA)
    for _ in range(int(rng.integers(1, 4))):
        cote = int(rng.integers(0, 4))
        c = quad[cote] + rng.uniform(0.15, 0.85) * (quad[(cote + 1) % 4] - quad[cote])
        d = rng.uniform(0, np.pi)
        v = np.array([np.cos(d), np.sin(d)]) * rng.uniform(30, 60)
        couleur = [(60, 235, 215), (190, 190, 190), (150, 60, 30)][int(rng.integers(0, 3))]
        cv2.line(image, tuple(int(x) for x in c - v), tuple(int(x) for x in c + v), couleur,
                 int(rng.integers(10, 20)), cv2.LINE_AA)


def _coins_page(rng, w, h, aire_min=0.05, aire_max=0.24):
    """Projette une page A4 vue par une caméra inclinée ; coins en ordre tl, tr, br, bl."""
    for _ in range(2000):
        aire = np.exp(rng.uniform(np.log(aire_min), np.log(aire_max))) * w * h
        demi_h = np.sqrt(aire * np.sqrt(2)) / 2
        page = np.array([[-1 / np.sqrt(2), -1, 0], [1 / np.sqrt(2), -1, 0],
                         [1 / np.sqrt(2), 1, 0], [-1 / np.sqrt(2), 1, 0]]) * demi_h
        tangage = np.radians(rng.uniform(0, 48))
        lacet = np.radians(rng.uniform(-15, 15))
        roulis = np.radians(rng.uniform(-35, 35) + (90 if rng.random() < 0.25 else 0))
        rz = np.array([[np.cos(roulis), -np.sin(roulis), 0], [np.sin(roulis), np.cos(roulis), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(tangage), -np.sin(tangage)], [0, np.sin(tangage), np.cos(tangage)]])
        ry = np.array([[np.cos(lacet), 0, np.sin(lacet)], [0, 1, 0], [-np.sin(lacet), 0, np.cos(lacet)]])
        p = page @ rz.T @ rx.T @ ry.T
        focale = 1.05 * w
        q = p[:, :2] * (focale / (focale + p[:, 2:3]))
        lo, hi = q.min(axis=0), q.max(axis=0)
        libre = np.array([w, h]) - (hi - lo) - 24
        if (libre <= 0).any():
            continue
        q = (q - lo + 12 + rng.uniform(0.15, 0.85, 2) * libre).astype("float32")
        if 0.9 * aire_min <= cv2.contourArea(q) / (w * h) <= 1.25 * aire_max:
            return q
    raise RuntimeError("placement impossible")


def generer(scene, indice, partition, pages, vide=False):
    """Retourne (image BGR uint8, coins tl/tr/br/bl) de façon déterministe.

    Avec vide=True, la même scène est rendue sans page (coins None) pour régler le refus.
    """
    rng = np.random.default_rng([GRAINES[partition], SCENES.index(scene), indice])
    w, h = TAILLE if scene != "gros_plan" else TAILLE[::-1]      # photo verticale de téléphone
    fond = _fond(rng, scene if scene != "gros_plan" else ("simple", "bois", "blanc_sur_blanc")[indice % 3], w, h)
    quad = _coins_page(rng, w, h) if scene != "gros_plan" else _coins_page(rng, w, h, 0.28, 0.72)
    if pages and rng.random() < 0.6:
        page = pages[int(rng.integers(0, len(pages)))]
    else:
        page = page_dessinee(rng)
    if scene == "objets":
        _objets_sur_table(rng, fond, quad)
    if scene == "objets" and not vide:
        decalee = quad + rng.uniform(-9, 9, (4, 2)).astype("float32")   # feuilles empilées dessous
        cv2.fillConvexPoly(fond, decalee.astype("int32"), (205, 205, 208), cv2.LINE_AA)
    ph, pw = page.shape[:2] if not vide else (2, 2)
    if vide:
        page = np.zeros((2, 2, 3), "uint8")
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), quad)
    calque = cv2.warpPerspective(page, m, (w, h), flags=cv2.INTER_AREA).astype("float32")
    alpha = cv2.warpPerspective(np.full((ph, pw), 255, "uint8"), m, (w, h)).astype("float32")[..., None] / 255
    if vide:
        alpha[:] = 0
    ombre = cv2.GaussianBlur(np.roll(alpha[..., 0], (3, 3), (0, 1)), (0, 0), 4)[..., None]
    image = fond * (1 - rng.uniform(0.02, 0.15) * ombre) * (1 - alpha) + calque * alpha
    if scene == "objets":
        _occlusions(rng, image, quad)
    lumiere = 1 + 0.07 * _bruit_lisse(rng, w, h, 420)
    if rng.random() < 0.35:                                   # ombre portée ou reflet
        a, b = rng.uniform(0, np.pi), rng.uniform(-150, 150)
        yy, xx = np.mgrid[0:h, 0:w].astype("float32")
        d = (xx - w / 2) * np.cos(a) + (yy - h / 2) * np.sin(a) - b
        lumiere = lumiere * (1 + rng.uniform(-0.28, 0.12) / (1 + np.exp(-d / rng.uniform(4, 40))))
    image = image * lumiere[..., None] * (1 + rng.uniform(-0.06, 0.06, 3))
    image = cv2.GaussianBlur(np.asarray(image, "float32"), (0, 0), float(rng.uniform(0.5, 1.8)))
    image += rng.normal(0, rng.uniform(1, 5), image.shape)
    image = np.clip(image, 0, 255).astype("uint8")
    _, code = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 95))])
    return cv2.imdecode(code, cv2.IMREAD_COLOR), None if vide else quad
