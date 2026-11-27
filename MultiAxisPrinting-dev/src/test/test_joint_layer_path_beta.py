"""Numerical objectives and interface contracts for the joint-field beta."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pyvista as pv
import torch

APP = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(APP), str(APP/'MultiAxisPrinting-dev/src')]
sys.path.append(str(APP/'ThreeAxisCollisionGenerator/runtime'))
from MultiAxisFieldGenerator.runtime.joint_path_beta import Options, PathField, stress_samples, farthest_indices
from MultiAxisFieldGenerator.runtime.joint_path_geometry import path_geometry, geodesic_loss
from algorithms.neuralSlicing.jointLayerPathBeta import JointLayerPathBeta, LoadJointLayerPathBeta


class JointBetaTests(unittest.TestCase):
    def test_schedule_preserves_tested_delays(self):
        o = Options()
        self.assertEqual(o.schedule(1), (0., .001, False))
        self.assertEqual(o.schedule(20), (1., .001, False))
        self.assertTrue(o.schedule(21)[2])
        self.assertEqual(o.schedule(30)[1], .001)
        self.assertEqual(o.schedule(120)[1], 1.)
        self.assertEqual(o.schedule(180)[1], 1.)
        for value in (float('nan'), -1.):
            with self.assertRaises(ValueError):
                Options(path_cross_weight=value)

    def test_path_network_matches_original_siren_initialization_and_function(self):
        from ThreeAxisCollisionGenerator.runtime.siren_pytorch import SirenNet
        torch.manual_seed(2026)
        old = SirenNet(3, 16, 1, 3, w0=10., w0_initial=7.).double()
        torch.manual_seed(2026)
        new = PathField(width=16, layers=3, frequency=10., initial_frequency=7.).double()
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, new.network.state_dict()[key], atol=0, rtol=0)
        x = torch.tensor([[.1, -.3, .2], [.6, .3, -.8]], dtype=torch.float64, requires_grad=True)
        a, b = old(x, compute_grads=False)['scalars'], new(x)['scalars']
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(a.sum(), x, retain_graph=True)[0], torch.autograd.grad(b.sum(), x)[0], atol=1e-12, rtol=1e-12)

    def test_geodesic_matches_circle_and_parameter_derivative_reference(self):
        x = torch.tensor([[2., 0., 0.], [0., 2., 0.]], dtype=torch.float64, requires_grad=True)
        f, g = x[:, 2], x[:, :2].square().sum(1)/2
        nf = torch.autograd.grad(f.sum(), x, create_graph=True)[0]
        ng = torch.autograd.grad(g.sum(), x, create_graph=True)[0]
        torch.testing.assert_close(path_geometry(nf, ng, x)['kappa_normalized'], torch.full((2,), .5, dtype=torch.float64))
        x = torch.tensor([[.2, .4, .6], [-.3, .2, .8]], dtype=torch.float64, requires_grad=True)
        a = torch.tensor(.13, dtype=torch.float64, requires_grad=True)
        b = torch.tensor(.37, dtype=torch.float64, requires_grad=True)
        f, g = x[:, 2]+a*x[:, 0].square(), x[:, 1]+b*torch.sin(x[:, 0])
        nf = torch.autograd.grad(f.sum(), x, create_graph=True)[0]
        ng = torch.autograd.grad(g.sum(), x, create_graph=True)[0]
        n = torch.nn.functional.normalize(nf, dim=1)
        tangent = torch.nn.functional.normalize(torch.linalg.cross(nf, ng), dim=1)
        jacobian = torch.stack([torch.autograd.grad(tangent[:, i].sum(), x, create_graph=True, retain_graph=True)[0] for i in range(3)], dim=1)
        acc = torch.einsum('bij,bj->bi', jacobian, tangent)
        reference = acc-n*(acc*n).sum(1, keepdim=True)
        actual = path_geometry(nf, ng, x)['geodesic_vector']
        torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
        ga = torch.autograd.grad(actual.square().sum(), (a, b), retain_graph=True)
        gr = torch.autograd.grad(reference.square().sum(), (a, b))
        for u, v in zip(ga, gr):
            torch.testing.assert_close(u, v, atol=1e-10, rtol=1e-10)

    def test_filter_matches_reference_and_handles_underflow(self):
        k = torch.tensor([.1, .2, .4], dtype=torch.float64, requires_grad=True)
        p = torch.tensor([.29, .3, .31], dtype=torch.float64, requires_grad=True)
        w = torch.sigmoid(200*(p-.3))
        expected = (w*(10*torch.relu(k-.2)).square()).sum()/w.detach().sum()
        actual = geodesic_loss(k, p, 1.)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual, (k, p), retain_graph=True), torch.autograd.grad(expected, (k, p))):
            torch.testing.assert_close(a, b)
        self.assertTrue(torch.isfinite(geodesic_loss(torch.ones(2), torch.full((2,), -100.), 1.)))

    def test_stress_selection_keeps_exact_original_rows(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        all_points = np.vstack([points+[i*2, 0, 0] for i in range(12)])
        cells = np.array([[4, *(np.arange(4)+i*4)] for i in range(12)]).ravel()
        mesh = pv.UnstructuredGrid(cells, np.full(12, 10, dtype=np.uint8), all_points)
        mesh.cell_data['vectors'] = np.tile([2., 0., 0.], (12, 1))
        mesh.cell_data['signed'] = np.arange(-6, 6, dtype=float)
        model = dict(vector_field='vectors', association='cell', signed_field='signed')
        x, s, ids = stress_samples(mesh, model, Options(region='tensile'))
        np.testing.assert_array_equal(ids, np.arange(7, 12))
        np.testing.assert_array_equal(x, mesh.cell_centers().points[ids])
        np.testing.assert_array_equal(s, np.tile([1., 0., 0.], (5, 1)))
        with self.assertRaisesRegex(ValueError, 'matching signed'):
            stress_samples(mesh, dict(model, signed_field='missing'), Options())

    def test_exact_fps_matches_reference(self):
        points = np.random.default_rng(4).normal(size=(700, 3))
        result = farthest_indices(points, 100, 919)
        nearest = np.full(len(points), np.inf)
        i = int(np.random.default_rng(919).integers(len(points)))
        expected = []
        for _ in range(100):
            expected.append(i)
            nearest = np.minimum(nearest, ((points-points[i])**2).sum(1))
            nearest[expected] = -1
            i = int(nearest.argmax())
        np.testing.assert_array_equal(result, expected)

    def test_ui_defaults_and_menu_keep_standard_algorithms(self):
        from algorithms.algorithmMenu import workflow_menu
        from utils.pyqtGraph.parameterPresentation import advanced_parameter_names
        p = JointLayerPathBeta.Parameters(python_executable=Path(sys.executable))
        self.assertEqual((p.network_layers, p.path_layers, p.epochs), (10, 15, 180))
        self.assertEqual((p.path_cross_weight, p.path_dot_weight), (10., 10.))
        self.assertIn('path_width', advanced_parameter_names(type(p)))
        menu = workflow_menu({'neuralSlicing': {'_classes': [JointLayerPathBeta, LoadJointLayerPathBeta]}})
        self.assertIn(JointLayerPathBeta, menu['Slicing']['Field generation']['Model']['Neural']['_classes'])
        self.assertIn(LoadJointLayerPathBeta, menu['Jobs']['Open saved result']['_classes'])
        self.assertEqual(LoadJointLayerPathBeta.Parameters().job, Path())
        with self.assertRaises(ValueError):
            JointLayerPathBeta.Parameters(path_cross_weight=float('nan'))

    def test_portable_project_registers_joint_links(self):
        from components.dataManager.projectIO import PATH_FIELDS
        self.assertTrue({'joint_path_job', 'joint_path_run'} <= PATH_FIELDS)


if __name__ == '__main__':
    unittest.main()
