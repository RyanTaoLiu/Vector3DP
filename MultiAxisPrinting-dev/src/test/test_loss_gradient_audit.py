"""Check loss-gradient algebra and the saved-checkpoint audit path."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import pyvista as pv
import torch

APP = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("loss_gradient_audit", APP/"scripts"/"inspect_loss_gradients.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
from fields import ScalarField


class GradientAuditTests(unittest.TestCase):
    def test_weighted_component_gradients_sum_to_full_loss_without_mutation(self):
        p = torch.nn.Parameter(torch.tensor([1., 2.]))
        unused = torch.nn.Parameter(torch.tensor([3.]))
        p.grad = torch.tensor([7., 9.])
        before = p.detach().clone()
        rows = audit.gradient_statistics(dict(a=p.square().sum(), b=p.square().sum()),
                                          dict(a=.5, b=2.), [p, unused], verify_sum=True)
        self.assertAlmostEqual(rows["components"]["a"]["raw_gradient_l2"], np.sqrt(20), places=6)
        self.assertAlmostEqual(rows["components"]["b"]["weighted_gradient_l2"], np.sqrt(80), places=6)
        self.assertAlmostEqual(rows["components"]["a"]["norm_share"], .2)
        self.assertAlmostEqual(rows["cosine"]["a"]["b"], 1.)
        self.assertAlmostEqual(rows["cancellation_ratio"], 1.)
        torch.testing.assert_close(p, before)
        torch.testing.assert_close(p.grad, torch.tensor([7., 9.]))
        self.assertIsNone(unused.grad)

    def test_equal_opposing_losses_cancel_and_disabled_loss_has_no_influence(self):
        p = torch.nn.Parameter(torch.tensor([1.]))
        rows = audit.gradient_statistics(dict(a=p.square().sum(), b=(p-2).square().sum(), disabled=p.sum()*1000),
                                          dict(a=1., b=1., disabled=0.), [p], verify_sum=True)
        self.assertEqual(rows["total_gradient_l2"], 0.)
        self.assertEqual(rows["cancellation_ratio"], 0.)
        self.assertEqual(rows["cosine"]["a"]["b"], -1.)
        self.assertEqual(rows["components"]["disabled"]["weighted_gradient_l2"], 0.)
        self.assertIsNone(rows["components"]["disabled"]["raw_gradient_l2"])

    def test_average_vectors_can_cancel_despite_large_per_batch_norms(self):
        rows = [dict(components=dict(a=dict(weighted_gradient_l2=2.))),
                dict(components=dict(a=dict(weighted_gradient_l2=2.)))]
        result = audit.mean_gradient_statistics(dict(a=torch.tensor([0.], dtype=torch.float64)), 2, rows)
        self.assertEqual(result["components"]["a"]["weighted_gradient_l2"], 0.)
        self.assertEqual(result["components"]["a"]["batch_noise_rms"], 2.)

    def test_schedules_and_collision_rejection(self):
        args = audit.training_parser().parse_args(["--mesh", "model.obj", "--start-checkpoint", "initial.pt"])
        args.collision_weight = 0.
        args.collision_weight_schedule = []
        args.gradient_norm_warmup_epochs = 5
        args.gradient_norm_transition_epochs = 5
        args.topology_regularization_ramp_epochs = 0
        first = audit.effective_weights(args, 0)
        last = audit.effective_weights(args, 10)
        self.assertEqual(first["variation"], 0.)
        self.assertEqual(first["small_gradient"], 0.)
        self.assertEqual(first["gradient_norm"], 1.)
        self.assertEqual(last["variation"], args.variation_weight)
        self.assertEqual(last["gradient_norm"], 0.)
        args.collision_weight = 1.
        with self.assertRaisesRegex(ValueError, "collision-disabled"):
            audit.effective_weights(args, 1)

    def test_saved_checkpoint_audit_is_repeatable_and_preserves_files(self):
        cache = APP/"data"/"field_gradient_audits"/"tests"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            root = Path(tmp)
            run = root/"job"/"run"
            run.mkdir(parents=True)
            mesh = pv.ImageData(dimensions=(3, 3, 3), spacing=(2.,)*3).cast_to_unstructured_grid().triangulate()
            mesh.save(root/"model.vtu")
            mesh.extract_surface(algorithm="dataset_surface").triangulate().save(root/"model.obj")
            points = np.random.default_rng(3).uniform(.1, 3.9, (50, 3))
            np.savetxt(root/"stress.txt", np.column_stack((points, np.tile([1., 0., 0.], (50, 1)))))
            args = audit.training_parser().parse_args(["--mesh", str(root/"model.obj"), "--start-checkpoint", str(root/"initial.pt")])
            args.volume_mesh = root/"model.vtu"
            args.grid_spacing = 1.
            args.up_axis = "z"
            args.base_band_mm = .2
            args.collision_weight = 0.
            args.collision_weight_schedule = []
            args.objective = "stress"
            args.stress_file = root/"stress.txt"
            args.stress_sampling = "fps"
            args.interior_batch = args.surface_batch = args.base_batch = args.stress_batch = 8
            args.base_weight = args.anchor_weight = args.support_weight = 0.
            config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
            field = ScalarField(width=8, layers=2, frequency=2.)
            state = dict(model_state_dict=field.state_dict(), field_spec=field.spec,
                         normalization=dict(center_mm=[2., 2., 2.], scale_mm=2.))
            torch.save(state, root/"initial.pt")
            torch.save(dict(state, epoch=2, config=config), run/"latest.pt")
            (run/"config.json").write_text(json.dumps(config))
            original = (run/"latest.pt").read_bytes()
            options = SimpleNamespace(device="cpu", seed=17, batches=2, epochs=[0, -1], include_disabled=False)
            first = audit.audit_job(root/"job", root/"audit1", options)
            second = audit.audit_job(root/"job", root/"audit2", options)
            self.assertEqual(first["checkpoints"], second["checkpoints"])
            self.assertEqual([row["epoch"] for row in first["checkpoints"]], [0, 2])
            self.assertEqual(original, (run/"latest.pt").read_bytes())
            self.assertTrue((root/"audit1"/"samples"/"batch_indices.npz").is_file())
            self.assertIn("Weighted gradient L2", audit.markdown_report(dict(jobs=[first])))


if __name__ == "__main__":
    unittest.main()
