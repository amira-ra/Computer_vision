"""Enchaînement complet : cartes, candidats, sélection, affinage."""
import cv2
import numpy as np

from .candidats import candidats_contours, candidats_lignes, candidats_zones_claires, _noyau
from .geometrie import intersection_droites, masque_valides, ordonner_lot
from .score import Mesures, echantillons, noter, preselection


# Sous cette note, le détecteur refuse de répondre. Seuil réglé sur les scènes « dev »
# avec et sans page : il garde toutes les bonnes détections et refuse 89 % des scènes vides.
SEUIL_REFUS = 3.0


def cartes_de_contours(small):
    """Cartes fermées (contours) et cartes fines (Hough)."""
    gris = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris, (5, 5), 0)
    mediane = float(np.median(flou))
    bas, haut = int(0.66 * mediane), int(min(255, 1.33 * mediane))
    if haut - bas < 30:
        bas, haut = 50, 150
    egalise = cv2.GaussianBlur(cv2.createCLAHE(3.0, (8, 8)).apply(gris), (5, 5), 0)
    adaptatif, faible = cv2.Canny(flou, bas, haut), cv2.Canny(flou, 12, 36)
    contraste = cv2.Canny(egalise, 20, 60)
    fermees = [cv2.morphologyEx(adaptatif, cv2.MORPH_CLOSE, _noyau(5), iterations=2),
               cv2.morphologyEx(faible, cv2.MORPH_CLOSE, _noyau(5)),
               cv2.morphologyEx(contraste, cv2.MORPH_CLOSE, _noyau(7), iterations=2)]
    return fermees, [adaptatif, faible]


def affiner(quad, mesures, rayon=3.0):
    """Recale chaque côté sur le maximum de gradient, puis recroise les droites."""
    points, normales = echantillons(quad[None], 60)
    points, normales = points[0], normales[0]
    decalages = np.arange(-rayon, rayon + 0.5, 0.5, dtype="float32")
    lignes = []
    for cote in range(4):
        q = points[cote][:, None] + decalages[None, :, None] * normales[cote]
        x, y = q[..., 0].astype("float32"), q[..., 1].astype("float32")
        gx = cv2.remap(mesures.gx, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gy = cv2.remap(mesures.gy, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        entrant = -(gx * normales[cote][0] + gy * normales[cote][1])
        rang = entrant.argmax(axis=1)
        fort = entrant.max(axis=1) > mesures.seuil
        if fort.sum() < 12:
            lignes.append((points[cote][0], points[cote][-1] - points[cote][0]))
            continue
        choisis = q[np.arange(len(q)), rang][fort].astype("float32")
        for _ in range(2):
            vx, vy, x0, y0 = cv2.fitLine(choisis, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            residu = np.abs((choisis[:, 0] - x0) * vy - (choisis[:, 1] - y0) * vx)
            garde = residu < max(1.0, 2.0 * float(np.median(residu)))
            if garde.sum() >= 10:
                choisis = choisis[garde]
        lignes.append((np.array([x0, y0]), np.array([vx, vy])))
    coins = [intersection_droites(*map(np.asarray, lignes[i - 1]), *map(np.asarray, lignes[i])) for i in range(4)]
    return np.array(coins, dtype="float32")


def generer_candidats(small, sources=("contours", "clair", "lignes")):
    forme = small.shape[:2]
    fermees, fines = cartes_de_contours(small)
    lots, noms = [], []
    if "contours" in sources:
        lots.append(candidats_contours(fermees))
        noms.append("contour")
    if "clair" in sources:
        lots.append(candidats_zones_claires(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 0]))
        noms.append("couleur")
    if "lignes" in sources:
        lots.append(candidats_lignes(fines, forme))
        noms.append("hough")
    quads = [np.asarray(lot, "float32").reshape(-1, 4, 2) for lot in lots]
    origine = np.repeat(np.arange(len(quads)), [len(q) for q in quads])
    quads = np.concatenate(quads)
    fini = np.isfinite(quads).all(axis=(1, 2))
    quads, origine = ordonner_lot(quads[fini]), origine[fini]
    valides = masque_valides(quads, forme)
    return quads[valides], origine[valides], noms, fermees[0]


def detecter(small, sources=("contours", "clair", "lignes"), finalistes=12):
    """Retourne (quad, confiance, méthode, carte) ; quad vaut None sans candidat."""
    quads, origine, noms, carte = generer_candidats(small, sources)
    if len(quads) == 0:
        return None, 0.0, None, carte
    mesures = Mesures(small)
    garde = preselection(quads, mesures)
    quads, origine = quads[garde], origine[garde]
    notes = noter(quads, mesures)
    ordre = np.argsort(-notes)[:finalistes]
    retenus, methodes = [], []
    for k in ordre:
        retenus.append(quads[k])
        methodes.append(noms[origine[k]])
        fin = affiner(quads[k], mesures)
        if np.isfinite(fin).all() and np.linalg.norm(fin - quads[k], axis=1).max() < 15:
            retenus.append(fin)
            methodes.append(noms[origine[k]])
    lot = np.array(retenus, "float32")
    notes = np.where(masque_valides(lot, small.shape[:2]), noter(lot, mesures, 60), -np.inf)
    gagnant = int(np.argmax(notes))
    quad, note = lot[gagnant], float(notes[gagnant])
    # Le score tolère 2 px d'écart : un dernier recalage serré fixe la position des côtés.
    fin = affiner(quad, mesures, 2.0)
    if np.isfinite(fin).all() and np.linalg.norm(fin - quad, axis=1).max() < 8:
        note_fin = float(noter(fin[None], mesures, 60)[0])
        if masque_valides(fin[None], small.shape[:2])[0] and note_fin > note - 0.5:
            quad, note = fin, max(note, note_fin)
    return quad, note, methodes[gagnant], carte
