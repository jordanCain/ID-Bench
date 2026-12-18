import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

if cv2 is not None:
    from ocr_registration import RegistrationReference, image_detail, refine_perspective


@unittest.skipUnless(cv2 is not None, "OpenCV is required for layout registration")
class PerspectiveRefinementTests(unittest.TestCase):
    def setUp(self):
        self.size = (600, 390)
        card = np.full((390, 600), 214, np.uint8)
        rng = np.random.default_rng(18)
        for _ in range(145):
            x, y = rng.integers([24, 22], [575, 365])
            color = int(rng.integers(30, 150))
            cv2.circle(card, (int(x), int(y)), int(rng.integers(2, 7)), color, -1)
        mask = np.zeros_like(card)
        mask[18:-18, 18:-18] = 255
        self.card = card
        self.template = RegistrationReference(image_detail(card), mask)
        self.corners = np.float32([[0, 0], [599, 0], [599, 389], [0, 389]])
        self.anchors = np.float32([[x, y] for x in (240, 280, 320, 360) for y in (55, 70, 85)])

    def test_refines_tilt_from_clustered_similarity_anchors(self):
        destination = np.float32([[112, 65], [692, 95], [674, 450], [93, 474]])
        expected = cv2.getPerspectiveTransform(self.corners, destination)
        photo = cv2.warpPerspective(self.card, expected, (820, 580))
        observed = cv2.perspectiveTransform(self.anchors[None], expected)[0]
        affine, _ = cv2.estimateAffinePartial2D(self.anchors, observed)
        initial = np.vstack([affine, [0, 0, 1]])

        refined = refine_perspective(photo, initial, self.size, self.template, self.anchors, observed)
        checkpoints = np.float32([[[100, 335], [500, 330], [350, 195], [250, 240]]])
        actual = cv2.perspectiveTransform(checkpoints, expected)
        before = np.linalg.norm(cv2.perspectiveTransform(checkpoints, initial) - actual, axis=2)
        after = np.linalg.norm(cv2.perspectiveTransform(checkpoints, refined) - actual, axis=2)
        self.assertLess(float(np.median(after)), 2.5)
        self.assertLess(float(np.median(after)), float(np.median(before)) / 4)

    def test_retains_an_already_aligned_card(self):
        initial = np.eye(3)
        refined = refine_perspective(
            self.card, initial, self.size, self.template, self.anchors, self.anchors,
        )
        self.assertIs(refined, initial)
