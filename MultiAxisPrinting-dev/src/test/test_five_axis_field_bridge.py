import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField, LoadFiveAxisFieldJob
from utils.multiAxisField import BUNDLE, constraint_region_surface, export_fea_inputs, prepare_job

TEST_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "five_axis_field_jobs" / "tests"


def stress_fixture():
    mesh = pv.ImageData(dimensions=(3,3,3), spacing=(4.,4.,4.)).cast_to_unstructured_grid().triangulate()
    mesh.cell_data["abs_max_principal_stress_vector"] = np.tile([100.,0.,0.], (mesh.n_cells,1))
    mesh.point_data["principal_stress"] = np.tile([0.,1.,0.], (mesh.n_points,1))
    mesh.cell_data["abs_max_principal_stress_signed"] = np.ones(mesh.n_cells)
    mesh.cell_data["max_principal_stress"] = np.ones(mesh.n_cells)
    return mesh


class FiveAxisBridgeTests(unittest.TestCase):
    def test_preview_matches_exported_face_centers_and_job_band(self):
        mesh = stress_fixture()
        mesh.points[:, 1] = mesh.points[:, 1] * .75 - 11
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(
                action="Prepare job only", objective="combined", output_folder=Path(tmp),
                up_axis="y", base_band_mm=1., base_alignment_weight=5.,
                support_on_base=False, collision_training=False,
            )
            surface, base, outside, band = constraint_region_surface(mesh, params)
            folder = prepare_job(mesh, "c:abs_max_principal_stress_vector", params)
            job = json.loads((folder / "job.json").read_text())
            self.assertEqual(job["model"]["base_band_mm"], band)
            self.assertFalse(job["training"]["support_on_base"])
            self.assertTrue(FiveAxisStressField.Parameters().support_on_base)

            exported = pv.read(folder / "model.obj")
            centers = exported.points[exported.faces.reshape(-1, 4)[:, 1:]].astype(float).mean(axis=1)
            preview_centers = surface.points[surface.faces.reshape(-1, 4)[:, 1:]].astype(float).mean(axis=1)
            cutoff = exported.points[:, 1].min() + band
            self.assertTrue(np.any(centers[:, 1] == cutoff))
            np.testing.assert_array_equal(preview_centers[base], centers[centers[:, 1] < cutoff])
            np.testing.assert_array_equal(preview_centers[outside], centers[centers[:, 1] >= cutoff])

    def test_top_stress_percentage_is_validated_and_forwarded_in_all_region(self):
        for value in [0, -1, 101, float('nan')]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                FiveAxisStressField.Parameters(stress_top_percent=value)
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(action='Prepare job only', output_folder=Path(tmp),
                stress_region='all', stress_top_percent=30.)
            mesh = stress_fixture()
            del mesh.cell_data['abs_max_principal_stress_signed']
            with self.assertRaisesRegex(ValueError, 'signed cell stress'):
                prepare_job(mesh, 'c:abs_max_principal_stress_vector', params)
            mesh.cell_data['abs_max_principal_stress_signed'] = np.arange(mesh.n_cells)+1.
            folder = prepare_job(mesh, 'c:abs_max_principal_stress_vector', params)
            sys.path.insert(0, str(BUNDLE.parent))
            from MultiAxisFieldGenerator.cli import load_job, training_command
            values, _ = load_job(folder/'job.json', action='build-initializer')
            self.assertEqual(values['stress_top_percent'], 30.)
            self.assertEqual(values['stress_signed_field'], 'abs_max_principal_stress_signed')
            self.assertIn('--stress-top-percent', training_command(values))

    def test_spaced_sdf_sampling_reaches_public_builder(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params=FiveAxisStressField.Parameters(action='Build / validate SDF',output_folder=Path(tmp),
                sdf_volume_spacing=2.5,sdf_resample_every=1000)
            folder=prepare_job(stress_fixture(),'c:abs_max_principal_stress_vector',params)
            sdf=json.loads((folder/'job.json').read_text())['builders']['sdf']
            self.assertEqual(sdf['sampling'],'grid-surface')
            self.assertEqual(sdf['steps'],10000)
            self.assertEqual(sdf['volume_spacing'],2.5)
            self.assertEqual(sdf['surface_spacing'],2.)
            self.assertEqual(sdf['resample_every'],1000)
            self.assertEqual(sdf['lr_decay_step'],5000)
            self.assertEqual(sdf['lr_decay_factor'],.2)
            self.assertEqual(sdf['validate_every'],500)
            self.assertEqual(sdf['checkpoint_selection'],'best-validation')

    def test_sdf_validation_action_is_independent_of_initializer_and_stress_region(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            mesh=stress_fixture()
            del mesh.cell_data['abs_max_principal_stress_signed']
            params=FiveAxisStressField.Parameters(action='Build / validate SDF',output_folder=Path(tmp),
                initializer_mode='Load saved',initializer_checkpoint=Path(tmp)/'missing_initializer.pt',
                collision_training=True,collision_tool_preset='Custom JSON files')
            folder=prepare_job(mesh,'c:abs_max_principal_stress_vector',params)
            job=json.loads((folder/'job.json').read_text())
            self.assertFalse(job['stress']['enabled'])
            self.assertEqual(job['training']['collision_weight'],0)
            self.assertEqual(job['training']['objective'],'support_free')
            sys.path.insert(0,str(BUNDLE.parent))
            from MultiAxisFieldGenerator.cli import load_job
            values,_=load_job(folder/'job.json',action='build-sdf')
            self.assertTrue(values['sdf_checkpoint'].endswith('sdf.pt'))

    def test_saved_sdf_selection_is_forwarded_and_missing_saved_file_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            path=Path(tmp)/'sdf.pt'
            params=FiveAxisStressField.Parameters(collision_training=True,sdf_mode='Load saved',
                sdf_checkpoint=path,output_folder=Path(tmp))
            with self.assertRaisesRegex(ValueError,'saved SDF'): prepare_job(stress_fixture(),'p:principal_stress',params)
            path.write_bytes(b'worker validates actual checkpoint contents')
            folder=prepare_job(stress_fixture(),'p:principal_stress',params)
            job=json.loads((folder/'job.json').read_text())
            self.assertEqual(job['model']['sdf_checkpoint'],str(path.resolve()))

    @classmethod
    def setUpClass(cls):
        TEST_OUTPUT.mkdir(parents=True, exist_ok=True)

    def test_export_preserves_geometry_and_selects_explicit_cell_field(self):
        mesh = stress_fixture()
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            folder = Path(tmp) / "export"
            report = export_fea_inputs(mesh, "c:abs_max_principal_stress_vector", folder)
            rows = np.loadtxt(folder / "stress.txt")
            np.testing.assert_allclose(rows[:, :3], mesh.cell_centers().points)
            np.testing.assert_allclose(rows[:, 3:], np.tile([1.,0.,0.], (mesh.n_cells,1)))
            saved = pv.read(folder / "fea.vtu")
            np.testing.assert_array_equal(saved.points, mesh.points)
            np.testing.assert_array_equal(saved.cells, mesh.cells)
            self.assertEqual(report["association"], "cell")
            self.assertFalse(report["magnitude_weighting"])

    def test_export_orients_inner_cavity_toward_void_not_into_material(self):
        grid = pv.ImageData(dimensions=(4,4,4), spacing=(2.,2.,2.))
        centers = grid.cell_centers().points
        material = grid.extract_cells(np.any(np.abs(centers - [3.,3.,3.]) > .5, axis=1)).triangulate()
        material.cell_data["stress"] = np.tile([1.,0.,0.], (material.n_cells,1))
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            folder = Path(tmp) / "cavity"
            export_fea_inputs(material, "c:stress", folder)
            surface = pv.read(folder / "model.obj")
            triangles = surface.points[surface.faces.reshape(-1,4)[:,1:]]
            centers = triangles.mean(1)
            normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
            normals /= np.linalg.norm(normals,axis=1)[:,None]
            cavity_faces = np.all((centers > 1.99) & (centers < 4.01), axis=1)
            self.assertTrue(cavity_faces.any())
            self.assertTrue(np.all(np.sum(normals[cavity_faces]*(np.asarray([3.,3.,3.])-centers[cavity_faces]),axis=1) > 0))

    def test_actions_can_be_instantiated_by_the_menu(self):
        self.assertEqual(FiveAxisStressField().name(), "5-Axis Stress Aligned Scalar Field")
        self.assertEqual(LoadFiveAxisFieldJob().name(), "Load 5-Axis Field Job")
        params = FiveAxisStressField.Parameters()
        self.assertEqual((params.epoch_mode, params.stress_sampling), ("sampled-steps", "fps"))
        self.assertEqual((params.network_width, params.network_layers), (128, 10))
        self.assertEqual(params.initializer_orientation, "Stress-informed planar")
        self.assertEqual((params.epochs, params.stress_region), (70, "tensile"))
        self.assertEqual((params.learning_rate_decay_every_epochs, params.learning_rate_decay_factor), (50, .4))
        self.assertEqual((params.topology_regularization_ramp_epochs,
                          params.topology_regularization_start_factor), (20, .05))
        self.assertEqual((params.gradient_norm_warmup_epochs, params.gradient_norm_transition_epochs,
                          params.gradient_norm_weight), (10, 10, 0.))

    def test_zero_stresses_are_omitted_and_scalar_inputs_rejected(self):
        mesh = stress_fixture()
        mesh.point_data["principal_stress"][:3] = 0
        mesh.point_data["stress_magnitude"] = np.ones(mesh.n_points)
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            report = export_fea_inputs(mesh, "p:principal_stress", Path(tmp) / "points")
            self.assertEqual(report["omitted_samples"], 3)
            with self.assertRaisesRegex(ValueError, "VECTOR"):
                export_fea_inputs(mesh, "p:stress_magnitude", Path(tmp) / "bad")

    def test_job_uses_world_coordinates_and_disables_collision_explicitly(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp), action="Prepare job only",collision_training=False,epoch_mode='full-pass')
            folder = prepare_job(stress_fixture(), "c:abs_max_principal_stress_vector", params)
            config = json.loads((folder / "job.json").read_text())
            self.assertEqual(config["training"]["collision_weight"], 0)
            self.assertEqual(config["model"]["up_axis"], "z")
            self.assertEqual(config["stress"]["coordinate_space"], "world")
            self.assertNotIn("sdf_checkpoint", config["model"])
            self.assertEqual(config["training"]["base_weight"], 0.)
            self.assertEqual(config["training"]["anchor_weight"], 0.)
            self.assertEqual(config["training"]["epoch_mode"], "full-pass")
            self.assertNotIn("steps_per_epoch", config["training"])
            self.assertEqual(config["stress"]["sampling"], "fps")
            sys.path.insert(0, str(BUNDLE.parent))
            from MultiAxisFieldGenerator.cli import load_job
            values, _ = load_job(folder / "job.json", action="build-initializer")
            self.assertTrue(Path(values["volume_mesh"]).is_file())
            self.assertEqual(values["objective"], "stress")

    def test_sampled_steps_keeps_explicit_step_budget(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp), action="Prepare job only",
                                                   epoch_mode="sampled-steps", steps_per_epoch=7)
            folder = prepare_job(stress_fixture(), "c:abs_max_principal_stress_vector", params)
            training = json.loads((folder / "job.json").read_text())["training"]
            self.assertEqual(training["epoch_mode"], "sampled-steps")
            self.assertEqual(training["steps_per_epoch"], 7)

    def test_loss_curvature_and_save_settings_reach_the_public_runner(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp), action="Prepare job only",
                curvature_weight=.7, curvature_radius_mm=12., variation_weight=.3, small_gradient_weight=.4,
                topology_regularization_ramp_epochs=12, topology_regularization_start_factor=.2,
                gradient_norm_warmup_epochs=8, gradient_norm_transition_epochs=6, gradient_norm_weight=.3,
                support_loss=True, support_weight=2., support_angle_deg=135., learning_rate=2e-5, stress_weight=.6,
                learning_rate_decay_every_epochs=25, learning_rate_decay_factor=.6,
                save_every_epochs=2, snapshot_every_epochs=3, validate_every_epochs=7,
                initializer_learning_rate=3e-4, initializer_gradient_weight=.8,
                sdf_learning_rate=4e-4, sdf_gradient_weight=.9)
            folder = prepare_job(stress_fixture(), "p:principal_stress", params)
            sys.path.insert(0, str(BUNDLE.parent))
            from MultiAxisFieldGenerator.cli import load_job
            values, _ = load_job(folder / "job.json", action="build-initializer")
            for name, expected in dict(curvature_weight=.7, curvature_radius_mm=12., variation_weight=.3,
                    small_gradient_weight=.4, support_weight=2., support_angle=135., learning_rate=2e-5,
                    topology_regularization_ramp_epochs=12, topology_regularization_start_factor=.2,
                    gradient_norm_warmup_epochs=8, gradient_norm_transition_epochs=6, gradient_norm_weight=.3,
                    learning_rate_decay_every_epochs=25, learning_rate_decay_factor=.6,
                    stress_weight=.6, save_every=2, snapshot_every=3, validate_every=7).items():
                self.assertEqual(values[name], expected)
            builders = json.loads((folder / "job.json").read_text())["builders"]
            self.assertEqual(builders["initializer"]["gradient_weight"], .8)
            self.assertEqual(builders["initializer"]["learning_rate"], 3e-4)
            self.assertEqual(builders["sdf"]["gradient_weight"], .9)

    def test_late_orientation_constraint_reaches_the_public_runner(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(
                output_folder=Path(tmp), action="Prepare job only",
                orientation_constraint_weight=2.5, orientation_max_angle_deg=72.,
                orientation_start_fraction=.6, orientation_ramp_fraction=.25,
                orientation_reference_samples=321, orientation_reference_update_every=5)
            folder = prepare_job(stress_fixture(), "p:principal_stress", params)
            sys.path.insert(0, str(BUNDLE.parent))
            from MultiAxisFieldGenerator.cli import load_job
            values, _ = load_job(folder / "job.json", action="build-initializer")
            self.assertEqual(values["orientation_constraint_weight"], 2.5)
            self.assertEqual(values["orientation_max_angle_deg"], 72.)
            self.assertEqual(values["orientation_start_fraction"], .6)
            self.assertEqual(values["orientation_ramp_fraction"], .25)
            self.assertEqual(values["orientation_reference_samples"], 321)
            self.assertEqual(values["orientation_reference_update_every"], 5)
            with self.assertRaisesRegex(ValueError, "start plus ramp"):
                FiveAxisStressField.Parameters(orientation_start_fraction=.8, orientation_ramp_fraction=.3)

    def test_size_frequency_reaches_initializer_and_training(self):
        import contextlib
        import io
        sys.path.insert(0, str(BUNDLE.parent))
        from MultiAxisFieldGenerator.cli import load_job, main
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            for extent, expected in [(150., 7.5), (300., 15.)]:
                mesh = stress_fixture()
                mesh.points = mesh.points * (extent / 8) + [100., -30., 5.]
                params = FiveAxisStressField.Parameters(output_folder=Path(tmp))
                folder = prepare_job(mesh, "p:principal_stress", params)
                values, _ = load_job(folder / "job.json", action="build-initializer")
                self.assertEqual(values["field_frequency"], expected)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    result = main([str(folder / "job.json"), "--action", "build-initializer", "--dry-run"])
                self.assertEqual(result, 0)
                command = json.loads(output.getvalue())["command"]
                self.assertEqual(float(command[command.index("--frequency") + 1]), expected)

    def test_manual_frequency_overrides_size(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp),
                frequency_mode="Manual", network_frequency=12.5)
            folder = prepare_job(stress_fixture(), "p:principal_stress", params)
            config = json.loads((folder / "job.json").read_text())
            self.assertEqual(config["model"]["field_frequency"], 12.5)

    def test_tensile_region_requires_signed_fea_and_reaches_trainer(self):
        mesh = stress_fixture()
        del mesh.cell_data["abs_max_principal_stress_signed"]
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp), stress_region="tensile", stress_threshold=.005,
                stress_sampling="fps", stress_samples=1000, stress_batch=500, interior_batch=500)
            with self.assertRaisesRegex(ValueError, "signed cell stress"):
                prepare_job(mesh, "c:abs_max_principal_stress_vector", params)
            mesh.cell_data["abs_max_principal_stress_signed"] = np.where(mesh.cell_centers().points[:,0] < 4., 2., -3.)
            folder = prepare_job(mesh, "c:abs_max_principal_stress_vector", params)
            sys.path.insert(0, str(BUNDLE.parent))
            from MultiAxisFieldGenerator.cli import load_job
            values, _ = load_job(folder / "job.json", action="build-initializer")
            self.assertEqual(values["stress_region"], "tensile")
            self.assertEqual(values["stress_threshold"], .005)
            self.assertEqual(values["stress_signed_field"], "abs_max_principal_stress_signed")
            self.assertEqual(values["stress_sampling"], "fps")
            self.assertEqual(values["stress_batch"], 500)
            self.assertEqual(values["interior_batch"], 500)

    def test_custom_collision_requires_tool_profiles(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp), collision_training=True,
                collision_tool_preset='Custom JSON files')
            with self.assertRaisesRegex(ValueError, "profile missing"):
                prepare_job(stress_fixture(), "p:principal_stress", params)

    def test_bundled_collision_profiles_are_snapshotted_and_resolve(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp), collision_training=True,
                collision_roots=64, field_query_batch=4096, sdf_query_batch=8192,
                collision_sparse_gradients=False)
            folder = prepare_job(stress_fixture(), "p:principal_stress", params)
            config = json.loads((folder / 'job.json').read_text())
            self.assertEqual(config['training']['collision_weight'], params.collision_weight)
            self.assertEqual((folder / config['tool']['training']).read_bytes(), (BUNDLE / 'tools/abb_training.json').read_bytes())
            self.assertEqual((folder / config['tool']['validation']).read_bytes(), (BUNDLE / 'tools/abb_nominal.json').read_bytes())
            sys.path.insert(0, str(BUNDLE.parent))
            from MultiAxisFieldGenerator.cli import load_job
            values, validation = load_job(folder / 'job.json', action='build-initializer')
            self.assertEqual(Path(values['tool_config']), folder / 'tools/training.json')
            self.assertEqual(values['collision_roots'], 64)
            self.assertEqual(values['online_witness_batch'], 64)
            self.assertEqual(values['online_witness_capacity'], 4096)
            self.assertEqual(values['field_query_batch'], 4096)
            self.assertEqual(values['sdf_query_batch'], 8192)
            self.assertTrue(values['disable_collision_pruning'])
            self.assertEqual(validation, folder / 'tools/validation.json')
            disabled_params = params.model_copy(update={'collision_retain_witnesses': False,
                'collision_witness_capacity': 2048, 'collision_witness_batch': 32})
            disabled_folder = prepare_job(stress_fixture(), 'p:principal_stress', disabled_params)
            disabled_values, _ = load_job(disabled_folder/'job.json', action='build-initializer')
            self.assertEqual(disabled_values['online_witness_batch'], 0)
            self.assertEqual(disabled_values['online_witness_capacity'], 2048)

    def test_existing_tool_paths_select_custom_preset(self):
        params = FiveAxisStressField.Parameters(training_tool=BUNDLE / 'tools/abb_training.json',
            validation_tool=BUNDLE / 'tools/abb_nominal.json')
        self.assertEqual(params.collision_tool_preset, 'Custom JSON files')

    def test_reusable_initializer_path_is_forwarded_without_overwriting_it(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            checkpoint = Path(tmp) / "saved.pt"
            checkpoint.write_bytes(b"existing checkpoint")
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp), initializer_mode="Load saved",
                                                    initializer_checkpoint=checkpoint,
                                                    base_band_mm=1., base_alignment_weight=2., base_anchor_weight=.01)
            folder = prepare_job(stress_fixture(), "p:principal_stress", params)
            config = json.loads((folder / "job.json").read_text())
            self.assertEqual(config["model"]["start_checkpoint"], str(checkpoint.resolve()))
            self.assertNotIn("field_frequency", config["model"])
            self.assertEqual(config["training"]["base_weight"], 2.)
            self.assertEqual(config["training"]["anchor_weight"], .01)
            self.assertEqual(checkpoint.read_bytes(), b"existing checkpoint")
            with self.assertRaises(FileExistsError):
                prepare_job(stress_fixture(), "p:principal_stress",
                            FiveAxisStressField.Parameters(output_folder=Path(tmp), initializer_save_path=checkpoint))

    def test_stress_informed_planar_option_reaches_the_public_builder(self):
        import contextlib
        import io
        sys.path.insert(0, str(BUNDLE.parent))
        from MultiAxisFieldGenerator.cli import main
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp),
                initializer_orientation="Stress-informed planar", stress_sampling="fps")
            folder = prepare_job(stress_fixture(), "p:principal_stress", params)
            config = json.loads((folder / "job.json").read_text())
            self.assertEqual(config["builders"]["initializer"]["planar_mode"], "stress-informed")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(folder / "job.json"), "--action", "build-initializer", "--dry-run"]), 0)
            command = json.loads(output.getvalue())["command"]
            self.assertEqual(command[command.index("--planar-mode")+1], "stress-informed")
            self.assertEqual(command[command.index("--stress-job")+1], str((folder / "job.json").resolve()))

    def test_new_initializer_can_save_a_reusable_copy_and_missing_load_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            destination = Path(tmp) / "reusable.pt"
            params = FiveAxisStressField.Parameters(output_folder=Path(tmp), initializer_save_path=destination)
            folder = prepare_job(stress_fixture(), "p:principal_stress", params)
            settings = json.loads((folder / "bridge_settings.json").read_text())
            self.assertEqual(settings["initializer_save_path"], str(destination.resolve()))
            with self.assertRaisesRegex(ValueError, "existing"):
                prepare_job(stress_fixture(), "p:principal_stress", FiveAxisStressField.Parameters(
                    output_folder=Path(tmp), initializer_mode="Load saved", initializer_checkpoint=destination))

    def test_saved_initializer_rejects_incompatible_coordinates_axis_and_sdf(self):
        worker_path = Path(__file__).resolve().parents[2] / "scripts" / "multiaxis_field_job.py"
        spec = importlib.util.spec_from_file_location("field_worker_test", worker_path)
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            volume = Path(tmp) / "volume.vtu"
            stress_fixture().save(volume)
            values = dict(volume_mesh=str(volume), up_axis="z")
            checkpoint = dict(normalization=dict(center_mm=[4.,4.,4.],scale_mm=4.,up_axis="z"),
                              field_spec=dict(width=8,layers=2,frequency=7.),kind="initializer")
            fake_torch = SimpleNamespace(load=Mock(return_value=checkpoint))
            with patch.dict(sys.modules, {"torch": fake_torch}):
                worker.validate_initializer(Path(tmp)/"saved.pt",values)
                checkpoint["normalization"]["center_mm"] = [0.,0.,0.]
                with self.assertRaisesRegex(ValueError, "normalization"):
                    worker.validate_initializer(Path(tmp)/"saved.pt",values)
                checkpoint["normalization"]["center_mm"] = [4.,4.,4.]
                checkpoint["normalization"]["up_axis"] = "y"
                with self.assertRaisesRegex(ValueError, "axis"):
                    worker.validate_initializer(Path(tmp)/"saved.pt",values)
                checkpoint["kind"] = "sdf"
                with self.assertRaisesRegex(ValueError, "SDF"):
                    worker.validate_initializer(Path(tmp)/"saved.pt",values)

    def test_generator_selector_keeps_point_and_cell_fields_distinct(self):
        from algorithms.algorithmWidget import AlgorithmWidget
        mesh = SimpleNamespace(list_field_names=lambda: {
            "point_vector": ["principal_stress"], "cell_vector": ["principal_stress"]},
            encode_field_reference=lambda association, name: ("p:" if association == "point" else "c:") + name)
        context = SimpleNamespace(algorithmCls=FiveAxisStressField,
                                  model=SimpleNamespace(get_mesh=lambda name: mesh))
        selector = Mock()
        AlgorithmWidget._update_field_selector(context, "fea", ["point_vector", "cell_vector"], selector)
        selector.addItems.assert_called_once_with(["p:principal_stress", "c:principal_stress"])


if __name__ == "__main__":
    unittest.main()
