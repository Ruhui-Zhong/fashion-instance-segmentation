import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fashion_v2.dataset import segmentation_to_mask
from fashion_v2.metrics import json_default, semantic_update
from fashion_v2.error_analysis import classify_image_errors, mask_iou_matrix, size_group
from fashion_v2.transforms import RandomHorizontalFlip, RandomPhotometric
from analyze_ablation import factorial_effect


class CoreTests(unittest.TestCase):
    def test_polygon_mask(self):
        polygon = [[2, 2, 8, 2, 8, 8, 2, 8]]
        mask = segmentation_to_mask(polygon, height=10, width=12)
        self.assertEqual(mask.shape, (10, 12))
        self.assertGreater(mask.sum(), 20)
        self.assertEqual(mask[0, 0], 0)

    def test_rle_decode_does_not_mutate_source(self):
        source = np.zeros((10, 12), dtype=np.uint8)
        source[2:8, 2:8] = 1
        rle = mask_utils.encode(np.asfortranarray(source))
        rle["counts"] = rle["counts"].decode("ascii")
        decoded = segmentation_to_mask(rle, height=10, width=12)
        self.assertIsInstance(rle["counts"], str)
        self.assertTrue(np.array_equal(source, decoded))
        self.assertIsInstance(json_default(rle["counts"].encode("ascii")), str)

    def test_flip_updates_boxes_and_masks(self):
        image = torch.zeros(3, 10, 20)
        mask = torch.zeros(1, 10, 20, dtype=torch.uint8)
        mask[0, 2:8, 2:8] = 1
        target = {"boxes": torch.tensor([[2., 2., 8., 8.]]), "masks": mask}
        image, target = RandomHorizontalFlip(1.0)(image, target)
        self.assertTrue(torch.equal(target["boxes"], torch.tensor([[12., 2., 18., 8.]])))
        self.assertEqual(int(target["masks"][0, :, 12:18].sum()), 36)
        self.assertEqual(int(target["masks"][0, :, 2:8].sum()), 0)

    def test_photometric_preserves_geometry(self):
        image = torch.rand(3, 8, 10)
        target = {"boxes": torch.tensor([[1., 2., 5., 7.]]),
                  "masks": torch.ones(1, 8, 10, dtype=torch.uint8)}
        boxes = target["boxes"].clone()
        masks = target["masks"].clone()
        transformed, transformed_target = RandomPhotometric(probability=1.0)(image, target)
        self.assertEqual(transformed.shape, image.shape)
        self.assertGreaterEqual(float(transformed.min()), 0.0)
        self.assertLessEqual(float(transformed.max()), 1.0)
        self.assertTrue(torch.equal(transformed_target["boxes"], boxes))
        self.assertTrue(torch.equal(transformed_target["masks"], masks))

    def test_factorial_effect_formula(self):
        result = factorial_effect(y00=1.0, y10=3.0, y01=2.0, y11=5.0)
        self.assertAlmostEqual(result["multi_scale_main_effect"], 2.5)
        self.assertAlmostEqual(result["color_main_effect"], 1.5)
        self.assertAlmostEqual(result["interaction_effect"], 1.0)

    def test_semantic_perfect_prediction(self):
        mask = np.zeros((1, 12, 12), dtype=np.uint8)
        mask[0, 2:10, 2:10] = 1
        target = {"masks": torch.from_numpy(mask), "labels": torch.tensor([9])}
        output = {
            "masks": torch.from_numpy(mask.astype(np.float32)).unsqueeze(1),
            "labels": torch.tensor([9]), "scores": torch.tensor([0.95]),
        }
        update, per_image = semantic_update(target, output, [9], 0.5, 0.5, 2)
        self.assertAlmostEqual(per_image[9]["iou"], 1.0)
        self.assertAlmostEqual(per_image[9]["dice"], 1.0)
        self.assertAlmostEqual(per_image[9]["boundary_f1"], 1.0)

    def test_error_analysis_categories(self):
        gt_masks = np.zeros((5, 64, 64), dtype=np.uint8)
        pred_masks = np.zeros((6, 64, 64), dtype=np.uint8)
        for index in range(5):
            gt_masks[index, index * 10:index * 10 + 4, 0:4] = 1
        pred_masks[0, 0:4, 0:4] = 1       # correct
        pred_masks[1, 10:14, 0:4] = 1     # wrong class
        pred_masks[2, 20:24, 0:4] = 1     # correct
        pred_masks[3, 20:24, 0:4] = 1     # duplicate, lower score
        pred_masks[4, 30:34, 2:6] = 1     # same-class IoU below 0.5
        pred_masks[5, 52:56, 10:14] = 1   # no GT overlap
        result = classify_image_errors(
            gt_labels=[1, 2, 4, 5, 6], gt_masks=gt_masks,
            pred_labels=[1, 3, 4, 4, 5, 7],
            pred_scores=[0.95, 0.90, 0.90, 0.80, 0.85, 0.75], pred_masks=pred_masks,
        )
        self.assertEqual(sorted(result["pred_status"]), sorted(
            ["correct", "classification", "correct", "duplicate", "localization", "background"]))
        self.assertEqual(sorted(result["gt_status"]), sorted(
            ["correct", "wrong_class", "correct", "poor_overlap", "no_prediction"]))

    def test_mask_iou_and_coco_size_groups(self):
        first = np.zeros((1, 10, 10), dtype=np.uint8)
        second = np.zeros((1, 10, 10), dtype=np.uint8)
        first[0, 0:4, 0:4] = 1
        second[0, 0:4, 2:6] = 1
        self.assertAlmostEqual(float(mask_iou_matrix(first, second)[0, 0]), 8 / 24)
        self.assertEqual(size_group(32 ** 2 - 1), "small")
        self.assertEqual(size_group(32 ** 2), "medium")
        self.assertEqual(size_group(96 ** 2), "large")


if __name__ == "__main__":
    unittest.main()
