from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np
import pyvista as pv

APP=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(APP/'scripts'),str(APP/'src')]
from three_axis_frame import pose_dataset,pose_layer_collection
from utils.projectedPipeline import export_layers


def legacy():
    layers=pv.MultiBlock()
    for i in range(3):
        surface=pv.Plane(center=(0,0,.2*(i+1)),i_resolution=1,j_resolution=1).triangulate()
        surface.field_data['layer_scalar']=[.1*(i+1)]
        layers[f'{i}_C{i}_M_0']=surface
    layers.field_data['generator_axes']=[3]
    layers.field_data['three_axis_job']=['/saved/3axis/job']
    for i in range(len(layers)):layers[i]=layers[i].copy()
    return layers


class LayerIdentityRecoveryTests(unittest.TestCase):
    def test_reproduces_indexed_assignment_name_loss(self):
        self.assertEqual(legacy().keys(),['Block-00','Block-01','Block-02'])

    def test_posed_collection_preserves_names_order_scalars_and_geometry_transform(self):
        layers=legacy()
        for index,name in enumerate(['3_C3_M_0','8_C8_M_0','15_C15_M_0']):layers.set_block_name(index,name)
        frame=dict(mode='Initializer normal',rotation=[[1,0,0],[0,0,-1],[0,1,0]],translation=[1,2,3],training_axis=[0,-1,0])
        names=layers.keys();points=[m.points.copy() for m in layers]
        posed=pose_layer_collection(layers,frame)
        self.assertEqual(posed.keys(),names)
        for i in range(3):
            np.testing.assert_allclose(posed[i].points,pose_dataset(layers[i],frame).points)
            np.testing.assert_array_equal(posed[i].field_data['layer_scalar'],layers[i].field_data['layer_scalar'])
            np.testing.assert_array_equal(layers[i].points,points[i])
        self.assertEqual(layers.keys(),names)

    def test_saved_legacy_vtm_exports_without_mutating_names_or_surfaces(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);legacy().save(root/'layers.vtm');layers=pv.read(root/'layers.vtm')
            original=[m.points.copy() for m in layers];names=layers.keys()
            mapping=export_layers(layers,root/'inputs')
            self.assertEqual(mapping,{'0_0':'Block-00','1_0':'Block-01','2_0':'Block-02'})
            report=json.loads((root/'layer_mapping.json').read_text())
            self.assertEqual(report['identity_policy'],'legacy_three_axis_block_names')
            for i in range(3):
                output=pv.read(root/'inputs'/f'{i}_0.obj')
                np.testing.assert_allclose(output.points[:,1],original[i][:,2])
                np.testing.assert_array_equal(layers[i].points,original[i])
            self.assertEqual(layers.keys(),names)

    def test_ambiguous_generics_are_not_silently_renumbered(self):
        def no_job(layers):del layers.field_data['three_axis_job']
        def reversed_scalar(layers):layers[1].field_data['layer_scalar']=[-.1]
        def missing_scalar(layers):del layers[1].field_data['layer_scalar']
        def duplicate_scalar(layers):layers[1].field_data['layer_scalar']=[.1]
        def nan_scalar(layers):layers[1].field_data['layer_scalar']=[np.nan]
        def mixed_names(layers):layers.set_block_name(1,'1_0')
        def reordered_names(layers):layers.set_block_name(0,'Block-04')
        def support(layers):layers[0].field_data['part']=['support']
        def paired(layers):layers.field_data['compatible_export']=['paired/job']
        for mutate in (no_job,reversed_scalar,missing_scalar,duplicate_scalar,nan_scalar,mixed_names,reordered_names,support,paired):
            with self.subTest(case=mutate.__name__),tempfile.TemporaryDirectory() as folder:
                layers=legacy();mutate(layers);target=Path(folder)/'inputs'
                with self.assertRaises(ValueError):export_layers(layers,target)
                self.assertFalse(target.exists())

    def test_explicit_indices_and_gaps_are_not_replaced_by_ordinals(self):
        layers=legacy()
        for i,name in enumerate(['3_0','8_2','15_0']):layers.set_block_name(i,name)
        with tempfile.TemporaryDirectory() as folder:
            mapping=export_layers(layers,Path(folder)/'inputs')
            self.assertEqual(list(mapping),['3_0','8_2','15_0'])


if __name__=='__main__':unittest.main()
