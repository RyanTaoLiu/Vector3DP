"""Nominal physical target detection, not scalar-step/distance estimation."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4
import numpy as np
import pyvista as pv

from utils.layerHeight import (AUTO_HEIGHT,HEIGHT_KEY,stamp_layer_height,height_from_layers,
    height_from_export,detected_height,resolve_nominal_height)
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths,ProjectedModelSupportToolpaths


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'),'Use tracked metadata validation')
class LayerHeightMetadataTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.root.mkdir(parents=True)

    def layers(self,height=None):
        data=pv.MultiBlock({'0_C0_M_0':pv.Plane()})
        return stamp_layer_height(data,height,'Test nominal target') if height is not None else data

    def test_exact_planar_slicer_records_requested_height_not_first_offset(self):
        from algorithms.slicer.planarSlicer import PlanarSlicer
        result=PlanarSlicer().run(PlanarSlicer.Parameters(layer_height_mm=.8,first_layer_mm=.2),
            mesh=SimpleNamespace(pv_mesh=pv.Cube(bounds=(0,4,0,4,0,3)).triangulate()))
        self.assertAlmostEqual(height_from_layers(result),.8)
        self.assertAlmostEqual(float(result.field_data['first_plane_projection_mm'][0]),.2)
        self.assertTrue(all(float(block.field_data[HEIGHT_KEY][0])==.8 for block in result))

    def test_scalar_extractor_records_nominal_for_arbitrary_field_name(self):
        from algorithms.slicer.slicer import Slicer
        mesh=pv.ImageData(dimensions=(3,3,3),spacing=(.4,.4,.4)).cast_to_unstructured_grid().triangulate()
        mesh['custom_scalar']=mesh.points[:,2]
        mesh.field_data[HEIGHT_KEY]=[9.]
        result=Slicer().run(Slicer.Parameters(sliceThickness=.3,needRemesh=False),
            mesh=SimpleNamespace(pv_mesh=mesh),field_name='custom_scalar')
        self.assertAlmostEqual(height_from_layers(result),.3)
        self.assertEqual(float(mesh.field_data[HEIGHT_KEY][0]),9.)

    def test_direct_guide_stamps_before_saving_vtm(self):
        from algorithms.slicer.directGuideSlicer import DirectGuideSlicer
        layers=self.layers()
        params=DirectGuideSlicer.Parameters(sliceThickness=.6,output_folder=self.root)
        with patch('utils.directGuideLayers.make_layers',return_value=layers):
            result=DirectGuideSlicer().run(params,mesh=SimpleNamespace(pv_mesh=pv.Cube().triangulate()))
        saved=next(self.root.glob('*/layers.vtm'))
        self.assertAlmostEqual(height_from_layers(result),.6)
        self.assertAlmostEqual(height_from_layers(pv.read(saved)),.6)

    def test_legacy_planar_height_alias_is_read(self):
        layers=self.layers();layers.field_data['layer_height_mm']=[.8]
        self.assertAlmostEqual(height_from_layers(layers),.8)

    def test_canonical_metadata_takes_priority_over_stale_alias_on_same_item(self):
        layers=self.layers(.8);layers.field_data['layer_height_mm']=[.2]
        self.assertAlmostEqual(height_from_layers(layers),.8)

    def test_nested_conflict_requires_manual_override(self):
        layers=self.layers(.8);layers[0].field_data[HEIGHT_KEY]=[.2]
        with self.assertRaisesRegex(ValueError,'Conflicting'):height_from_layers(layers)
        params=ProjectedToolpaths.Parameters(nominal_height_source='Manual',nominal_layer_height=.4)
        self.assertIs(resolve_nominal_height(params,layers),params)

    def test_missing_metadata_never_uses_scalar_step_or_first_layer(self):
        layers=self.layers()
        layers.field_data['scalar_step']=[.8]
        layers.field_data['first_plane_projection_mm']=[.8]
        layers[0].field_data['layer_scalar']=[.8]
        self.assertIsNone(height_from_layers(layers))

    def test_invalid_heights_are_rejected(self):
        for value in (0.,-1.,float('nan'),float('inf')):
            layers=self.layers();layers.field_data[HEIGHT_KEY]=[value]
            with self.assertRaises(ValueError):height_from_layers(layers)

    def test_automatic_runtime_does_not_mutate_saved_manual_number(self):
        params=ProjectedToolpaths.Parameters(nominal_layer_height=.2)
        result=resolve_nominal_height(params,self.layers(.8))
        self.assertAlmostEqual(result.nominal_layer_height,.8)
        self.assertAlmostEqual(params.nominal_layer_height,.2)

    def test_manual_override_and_missing_metadata_keep_configured_number(self):
        params=ProjectedToolpaths.Parameters(nominal_height_source='Manual',nominal_layer_height=.4)
        self.assertIs(resolve_nominal_height(params,self.layers(.8)),params)
        auto=ProjectedToolpaths.Parameters(nominal_layer_height=.6)
        self.assertIs(resolve_nominal_height(auto,self.layers()),auto)

    def test_paired_export_uses_saved_model_nominal_not_support_or_grid_spacing(self):
        (self.root/'compatible_export.json').write_text(json.dumps(dict(nominal_layer_height=.8,
            support_layer_spacing=.2,spacing=.1)))
        self.assertAlmostEqual(height_from_export(self.root),.8)
        params=ProjectedModelSupportToolpaths.Parameters()
        self.assertAlmostEqual(resolve_nominal_height(params,None,self.root).nominal_layer_height,.8)

    def test_legacy_rebuild_configuration_is_supported(self):
        (self.root/'rebuild_pipeline.json').write_text(json.dumps(dict(settings=dict(layer_spacing=.6,spacing=.1))))
        self.assertAlmostEqual(height_from_export(self.root),.6)

    def test_source_link_can_supply_paired_metadata(self):
        (self.root/'compatible_export.json').write_text(json.dumps(dict(nominal_layer_height=.8)))
        layers=self.layers();layers.field_data['compatible_export']=[str(self.root)]
        self.assertAlmostEqual(detected_height(layers),.8)

    def test_vtm_roundtrip_and_selected_patch_preserve_height(self):
        layers=self.layers(.8);path=self.root/'layers.vtm';layers.save(path)
        loaded=pv.read(path)
        self.assertAlmostEqual(height_from_layers(loaded),.8)
        self.assertAlmostEqual(height_from_layers(loaded[0]),.8)

    def test_dialog_detects_selection_changes_and_preserves_manual_override(self):
        from algorithms.algorithmWidget import AlgorithmWidget
        from test_toolpath_job_defaults import Model
        model=Model()
        model.meshes['five'].pv_mesh=self.layers(.8)
        model.meshes['three'].pv_mesh=self.layers(.3)
        widget=AlgorithmWidget(ProjectedToolpaths,model=model);self.addCleanup(widget.close)
        root=widget.param_root
        root.child('planning_approach').setValue('Projected')
        root.child('tool_motion').setValue('Fixed-axis')
        self.assertAlmostEqual(root.child('nominal_layer_height').value(),.8)
        self.assertFalse(root.child('nominal_layer_height').opts['enabled'])
        root.child('nominal_height_source').setValue('Manual')
        root.child('nominal_layer_height').setValue(.4)
        widget.mesh_selector.setCurrentText('three')
        self.assertAlmostEqual(root.child('nominal_layer_height').value(),.4)
        root.child('nominal_height_source').setValue(AUTO_HEIGHT)
        self.assertAlmostEqual(root.child('nominal_layer_height').value(),.3)

    def test_dialog_manual_choice_is_saved(self):
        from algorithms.algorithmWidget import AlgorithmWidget
        from test_toolpath_job_defaults import Model
        model=Model();model.meshes['five'].pv_mesh=self.layers(.8)
        widget=AlgorithmWidget(ProjectedToolpaths,model=model);self.addCleanup(widget.close)
        widget.param_root.child('nominal_height_source').setValue('Manual')
        widget.param_root.child('nominal_layer_height').setValue(.4)
        widget.remember_settings()
        restored=AlgorithmWidget(ProjectedToolpaths,model=model);self.addCleanup(restored.close)
        self.assertEqual(restored.param_root.child('nominal_height_source').value(),'Manual')
        self.assertAlmostEqual(restored.param_root.child('nominal_layer_height').value(),.4)

    def test_paired_folder_picker_updates_detected_height(self):
        from algorithms.algorithmWidget import AlgorithmWidget
        from test_toolpath_job_defaults import Model
        (self.root/'compatible_export.json').write_text(json.dumps(dict(nominal_layer_height=.8)))
        widget=AlgorithmWidget(ProjectedModelSupportToolpaths,model=Model());self.addCleanup(widget.close)
        widget.param_root.child('compatible_folder').setValue(str(self.root))
        self.assertAlmostEqual(widget.param_root.child('nominal_layer_height').value(),.8)

    def test_paired_loader_restores_height_on_both_collections(self):
        from utils.curvedSupport import load_results
        (self.root/'compatible_export.json').write_text(json.dumps(dict(nominal_layer_height=.8)))
        for part in ('model','support'):
            pv.Plane(direction=(0,1,0)).save(self.root/f'{part}.obj')
            (self.root/f'{part}_layer_manifest.json').write_text(json.dumps([
                dict(main_index=0,sub_index=0,file=f'{part}.obj',scalar=0.)]))
        result=load_results(self.root,'y')
        for name in ('Model layers','Support layers'):
            self.assertAlmostEqual(height_from_layers(result[name]),.8)

    def test_three_and_five_axis_generated_layers_record_requested_height(self):
        from utils import multiAxisField,threeAxisField
        field=pv.ImageData(dimensions=(2,2,2)).cast_to_unstructured_grid()
        field['slicer_value']=field.points[:,2]
        field.save(self.root/'field.vtu')
        self.layers().save(self.root/'layers.vtm')
        (self.root/'interface_outputs.json').write_text(json.dumps(dict(field='field.vtu',layers='layers.vtm')))
        with patch.object(multiAxisField,'run_cli'):
            five=multiAxisField.train_job(self.root,None,layer_height=.8,train=False)
        with patch.object(threeAxisField,'run_cli'):
            three=threeAxisField.execute_job(self.root,None,train=False,layer_height=.6,max_layers=100,
                grid_spacing=1.,max_grid_points=1000,device='cpu')
        self.assertAlmostEqual(height_from_layers(five['layers']),.8)
        self.assertAlmostEqual(height_from_layers(three['layers']),.6)
        self.assertNotIn(HEIGHT_KEY,five['field'].field_data)
        self.assertNotIn(HEIGHT_KEY,three['field'].field_data)


if __name__=='__main__':unittest.main()
