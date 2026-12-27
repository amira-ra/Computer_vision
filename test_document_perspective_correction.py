import itertools
import unittest

import cv2
import numpy as np

from document_perspective_correction import (
    _edge_distance_map,
    _quad_iou,
    _quad_side_support,
    compute_perspective_matrix,
    order_points,
)


def _rotated_rectangle(angle_degrees):
    rectangle = np.array(
        [[-20, -40], [20, -40], [20, 40], [-20, 40]], dtype="float32"
    )
    angle = np.radians(angle_degrees)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype="float32",
    )
    return rectangle @ rotation.T + np.array([100, 100], dtype="float32")


class OrderPointsTests(unittest.TestCase):
    def test_order_is_stable_for_rotated_diamond_and_perspective_quads(self):
        quads = [_rotated_rectangle(angle) for angle in (0, 20, 45, 60, 90, 130, 180)]
        quads.extend(
            [
                np.array([[50, 20], [80, 50], [50, 80], [20, 50]], dtype="float32"),
                np.array([[35, 15], [110, 30], [100, 125], [20, 100]], dtype="float32"),
            ]
        )

        for quad in quads:
            with self.subTest(quad=quad.tolist()):
                expected = order_points(quad)
                for permutation in itertools.permutations(range(4)):
                    actual = order_points(quad[list(permutation)])
                    np.testing.assert_array_equal(actual, expected)

                contour = expected.reshape(-1, 1, 2)
                self.assertTrue(cv2.isContourConvex(contour))
                signed_area = 0.5 * np.sum(
                    expected[:, 0] * np.roll(expected[:, 1], -1)
                    - expected[:, 1] * np.roll(expected[:, 0], -1)
                )
                self.assertGreater(signed_area, 0)

                start = min(
                    quad,
                    key=lambda point: (
                        float(point[0] + point[1]),
                        float(point[1]),
                        float(point[0]),
                    ),
                )
                np.testing.assert_array_equal(expected[0], start)

    def test_warp_maps_each_ordered_corner_to_its_destination_corner(self):
        quads = [_rotated_rectangle(angle) for angle in (0, 30, 60, 90)]
        quads.append(
            np.array([[40, 20], [140, 35], [155, 140], [25, 120]], dtype="float32")
        )
        colors = (
            (0, 0, 255),
            (0, 255, 0),
            (255, 0, 0),
            (0, 255, 255),
        )

        for quad in quads:
            with self.subTest(quad=quad.tolist()):
                ordered = order_points(quad)
                image = np.zeros((200, 200, 3), dtype="uint8")
                cv2.fillConvexPoly(image, np.rint(ordered).astype("int32"), (80, 80, 80))
                for point, color in zip(ordered, colors):
                    cv2.circle(image, tuple(np.rint(point).astype("int32")), 7, color, -1)

                matrix, (width, height) = compute_perspective_matrix(ordered)
                warped = cv2.warpPerspective(
                    image, matrix, (width, height), flags=cv2.INTER_NEAREST
                )
                self.assertEqual(warped.shape[:2], (height, width))

                destinations = (
                    (0, 0),
                    (width - 1, 0),
                    (width - 1, height - 1),
                    (0, height - 1),
                )
                for (x, y), color in zip(destinations, colors):
                    patch = warped[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
                    self.assertTrue(
                        np.any(np.all(patch == color, axis=2)),
                        f"corner color {color} was not mapped to {(x, y)}",
                    )

    def test_side_support_penalizes_a_missing_document_edge(self):
        quad = np.array([[20, 20], [100, 20], [100, 100], [20, 100]], dtype="float32")
        complete_edges = np.zeros((128, 128), dtype="uint8")
        cv2.polylines(complete_edges, [quad.astype("int32")], True, 255, 1)
        incomplete_edges = complete_edges.copy()
        cv2.line(incomplete_edges, (20, 100), (20, 20), 0, 3)

        complete_support = _quad_side_support(quad, _edge_distance_map(complete_edges))
        incomplete_support = _quad_side_support(quad, _edge_distance_map(incomplete_edges))

        self.assertGreater(complete_support, 0.9)
        self.assertLess(incomplete_support, complete_support)

    def test_quad_iou_distinguishes_same_and_separate_regions(self):
        first = np.array([[10, 10], [50, 10], [50, 60], [10, 60]], dtype="float32")
        separate = first + np.array([70, 0], dtype="float32")

        self.assertAlmostEqual(_quad_iou(first, first), 1.0)
        self.assertAlmostEqual(_quad_iou(first, separate), 0.0)


if __name__ == "__main__":
    unittest.main()
