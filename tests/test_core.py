import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fedids import metrics as M
from fedids.model import MLP
from fedids.privacy import PairwiseMasker, clip_update, epsilon, sigma_for_epsilon


class Core(unittest.TestCase):
    def test_clip_bounds_norm(self):
        d, n = clip_update(np.ones(100) * 3, 2.0)
        self.assertAlmostEqual(np.linalg.norm(d), 2.0, places=6)
        d2, _ = clip_update(np.ones(4) * 0.1, 2.0)
        np.testing.assert_allclose(d2, 0.1)

    def test_secagg_masks_cancel(self):
        m = PairwiseMasker(8, 500, seed=1); rng = np.random.default_rng(0)
        u = [rng.standard_normal(500) * 0.01 for _ in range(8)]
        masked = [m.mask(i, u[i], 3) for i in range(8)]
        self.assertGreater(np.abs(masked[0] - u[0]).max(), 0.1)      # individual update hidden
        self.assertLess(np.abs(sum(masked) - sum(u)).max(), 1e-8)    # aggregate preserved

    def test_accountant_monotone_and_calibration(self):
        self.assertLess(epsilon(2.0, 12), epsilon(1.0, 12))
        self.assertLess(epsilon(1.0, 6), epsilon(1.0, 12))
        s = sigma_for_epsilon(8.816, 12)
        self.assertLessEqual(epsilon(s, 12), 8.816 + 1e-6); self.assertGreater(epsilon(s * 0.98, 12), 8.816)

    def test_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(0); mdl = MLP(6, (5, 4)); w = mdl.init(rng).astype(np.float64)
        x = rng.standard_normal((20, 6)); y = (rng.random(20) > 0.5).astype(float)
        _, g = mdl.loss_and_grad(w.astype(np.float32), x.astype(np.float32), y)
        for i in rng.integers(0, len(w), 8):
            e = np.zeros_like(w); e[i] = 1e-5
            num = (mdl.loss_and_grad(w + e, x, y)[0] - mdl.loss_and_grad(w - e, x, y)[0]) / 2e-5
            self.assertAlmostEqual(float(g[i]), num, places=3)

    def test_auc(self):
        self.assertAlmostEqual(M.roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertAlmostEqual(M.pr_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.8333333, places=5)


if __name__ == "__main__":
    unittest.main()
