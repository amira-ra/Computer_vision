import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

import donnees_synthetiques as synth
from docscan.geometrie import iou_quads, masque_valides, ordonner_lot
from docscan.redressement import matrice_perspective, rapport_largeur_hauteur
from document_perspective_correction import correct_perspective, order_points

ICI = os.path.dirname(os.path.abspath(__file__))


def iou_resultat(res, image, gt):
    if not res["ok"]:
        return 0.0
    echelle = np.array([res["small"].shape[1] / image.shape[1], res["small"].shape[0] / image.shape[0]])
    return iou_quads((res["quad"] / echelle).astype("float32"), gt)


def projeter(tangage, lacet, focale, w=1280, h=720, demi=200.0):
    """Coins image d'une page A4 vue par une caméra centrée."""
    a, b = np.radians(tangage), np.radians(lacet)
    page = np.array([[-1, -np.sqrt(2), 0], [1, -np.sqrt(2), 0], [1, np.sqrt(2), 0], [-1, np.sqrt(2), 0]]) * demi / np.sqrt(2)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    p = page @ rx.T @ ry.T
    return (p[:, :2] * focale / (focale + p[:, 2:]) + [w / 2, h / 2]).astype("float32")


class Entrees(unittest.TestCase):
    def test_images_invalides(self):
        for image in (None, "x", np.zeros((0, 5, 3), np.uint8), np.zeros((9, 9, 3)), np.zeros((9, 9, 5), np.uint8)):
            with self.subTest(type=type(image)), self.assertRaises(ValueError):
                correct_perspective(image)

    def test_dimensions_extremes_sans_exception(self):
        for forme in ((1, 1), (1, 2000), (2000, 3), (20, 20)):
            with self.subTest(forme=forme):
                self.assertFalse(correct_perspective(np.zeros((*forme, 3), np.uint8))["ok"])

    def test_gris_et_bgra(self):
        image, gt = synth.generer("simple", 0, "dev", [])
        for variante in (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)):
            self.assertGreater(iou_resultat(correct_perspective(variante), image, gt), 0.9)

    def test_moteur_inconnu(self):
        with self.assertRaises(ValueError):
            correct_perspective(np.zeros((50, 50, 3), np.uint8), moteur="v3")


class Detection(unittest.TestCase):
    def test_chaque_type_de_scene(self):
        for scene in synth.SCENES:
            image, gt = synth.generer(scene, 1, "dev", [])
            with self.subTest(scene=scene):
                self.assertGreater(iou_resultat(correct_perspective(image), image, gt), 0.9)

    def test_refus_sans_document(self):
        bruit = np.random.default_rng(0).integers(0, 255, (500, 700, 3), np.uint8)
        for image in (np.zeros((500, 700, 3), np.uint8), np.full((500, 700, 3), 200, np.uint8), bruit):
            self.assertFalse(correct_perspective(image)["ok"])

    def test_confiance_bornee_et_deterministe(self):
        image, _ = synth.generer("bois", 2, "dev", [])
        a, b = correct_perspective(image), correct_perspective(image)
        self.assertTrue(0.5 <= a["confidence"] <= 1)
        np.testing.assert_array_equal(a["quad"], b["quad"])

    def test_ancien_moteur_disponible(self):
        image, gt = synth.generer("simple", 0, "dev", [])
        self.assertGreater(iou_resultat(correct_perspective(image, "v1"), image, gt), 0.9)


class Geometrie(unittest.TestCase):
    def test_ordre_identique_a_order_points(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            quad = projeter(rng.uniform(0, 45), rng.uniform(-30, 30), 1300)
            np.testing.assert_allclose(ordonner_lot(quad[rng.permutation(4)][None])[0], order_points(quad), rtol=1e-6)

    def test_quadrilateres_invalides(self):
        carre = np.float32([[100, 100], [300, 100], [300, 300], [100, 300]])
        croise = carre[[0, 2, 1, 3]]
        hors_image = carre + 5000
        minuscule = carre / 50
        np.testing.assert_array_equal(
            masque_valides(np.stack([carre, croise, hors_image, minuscule]), (500, 500)), [True, False, False, False])


class Proportions(unittest.TestCase):
    def test_a4_retrouve_en_vue_inclinee(self):
        for tangage, lacet in ((0, 0), (35, 10), (45, -15), (25, 25)):
            with self.subTest(tangage=tangage, lacet=lacet):
                rapport = rapport_largeur_hauteur(projeter(tangage, lacet, 1300), (1280, 720))
                self.assertAlmostEqual(rapport * np.sqrt(2), 1.0, delta=0.05)

    def test_format_impose(self):
        quad = projeter(40, 5, 1300)
        _, (w, h) = matrice_perspective(quad, (1280, 720), "a4")
        self.assertAlmostEqual(w / h, 210 / 297, delta=0.01)

    def test_coins_envoyes_aux_coins(self):
        quad = projeter(30, 10, 1300)
        matrice, (w, h) = matrice_perspective(quad, (1280, 720))
        np.testing.assert_allclose(cv2.perspectiveTransform(quad[None], matrice)[0],
                                   [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], atol=0.05)


class LigneDeCommande(unittest.TestCase):
    def lancer(self, *arguments):
        return subprocess.run([sys.executable, "document_perspective_correction.py", *arguments],
                              cwd=ICI, capture_output=True, text=True, timeout=60)

    def test_noms_identiques_et_fichier_corrompu(self):
        image, _ = synth.generer("simple", 0, "dev", [])
        with tempfile.TemporaryDirectory() as entree, tempfile.TemporaryDirectory() as sortie:
            cv2.imwrite(os.path.join(entree, "a.jpg"), image)
            cv2.imwrite(os.path.join(entree, "a.png"), image)
            with open(os.path.join(entree, "casse.jpg"), "w") as f:
                f.write("pas une image")
            resultat = self.lancer(entree, "-o", sortie)
            self.assertIn("casse.jpg", resultat.stderr)
            self.assertEqual(sum(n.endswith("_corrige.jpg") for n in os.listdir(sortie)), 2)

    def test_chemin_introuvable(self):
        resultat = self.lancer("/chemin/absent")
        self.assertEqual(resultat.returncode, 1)
        self.assertIn("introuvable", resultat.stderr)


if __name__ == "__main__":
    unittest.main()
