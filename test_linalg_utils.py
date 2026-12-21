"""Unit tests for linalg_utils."""

import math
import unittest

import numpy as np

from linalg_utils import (
    analyze_matrix,
    apply_centered_affine_image,
    compute_image_svd,
    create_sample_image,
    interpolate_matrix,
    projection_matrix_2d,
    reconstruct_svd_image,
    reflection_matrix_2d,
    rotation_matrix_2d,
    rotation_matrix_3d,
    scaling_matrix_2d,
    shear_matrix_2d,
    vector_pair_metrics,
)


class TestLinalgUtils(unittest.TestCase):
    def test_rotation_2d_orthogonality(self):
        rot = rotation_matrix_2d(90.0)
        np.testing.assert_allclose(rot @ np.array([1.0, 0.0]), [0.0, 1.0], atol=1e-9)
        analysis = analyze_matrix(rot)
        self.assertAlmostEqual(analysis.determinant, 1.0, places=6)
        self.assertTrue(analysis.is_invertible)

    def test_singular_projection_detected(self):
        proj = projection_matrix_2d(30.0)
        analysis = analyze_matrix(proj)
        self.assertAlmostEqual(analysis.determinant, 0.0, places=7)
        self.assertEqual(analysis.rank, 1)
        self.assertFalse(analysis.is_invertible)

    def test_interpolation_endpoints(self):
        mat = shear_matrix_2d(1.2, -0.4)
        np.testing.assert_allclose(interpolate_matrix(mat, 0.0), np.eye(2))
        np.testing.assert_allclose(interpolate_matrix(mat, 1.0), mat)

    def test_rotation_3d_preserves_volume(self):
        rot = rotation_matrix_3d(25.0, -40.0, 60.0)
        analysis = analyze_matrix(rot)
        self.assertAlmostEqual(analysis.determinant, 1.0, places=6)
        self.assertEqual(analysis.rank, 3)

    def test_vector_pair_metrics(self):
        metrics = vector_pair_metrics([1.0, 0.0, 0.0], [0.0, 2.0, 0.0])
        self.assertAlmostEqual(metrics["dot"], 0.0)
        self.assertAlmostEqual(metrics["angle_deg"], 90.0)
        np.testing.assert_allclose(metrics["cross"], [0.0, 0.0, 2.0])

    def test_image_affine_and_singular_error(self):
        img = create_sample_image(120, 90)
        rotated = apply_centered_affine_image(img, rotation_matrix_2d(45.0))
        self.assertEqual(rotated.size, (120, 90))
        self.assertEqual(rotated.mode, "RGB")

        with self.assertRaises(ValueError):
            apply_centered_affine_image(img, scaling_matrix_2d(1.0, 0.0))

        # Reflection should keep dimensions and invert cleanly
        reflected = apply_centered_affine_image(img, reflection_matrix_2d("y"))
        self.assertEqual(reflected.size, (120, 90))

    def test_svd_reconstruction_full_rank_accuracy(self):
        img = create_sample_image(120, 90)
        svd_rgb = compute_image_svd(img, grayscale=False)
        low_img, low_stats = reconstruct_svd_image(svd_rgb, 5)
        full_img, full_stats = reconstruct_svd_image(svd_rgb, svd_rgb.max_rank)

        self.assertEqual(low_img.size, (120, 90))
        self.assertEqual(full_img.size, (120, 90))
        self.assertGreater(full_stats["energy_pct"], low_stats["energy_pct"])
        self.assertLess(full_stats["relative_error_pct"], 1.0)
        self.assertTrue(math.isinf(full_stats["psnr_db"]) or full_stats["psnr_db"] > 45.0)


if __name__ == "__main__":
    unittest.main()
