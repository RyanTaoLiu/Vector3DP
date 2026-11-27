"""New vertices from a flat-base cut must stay inside the support solid."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
import numpy as np
import pyvista as pv

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved.tree_geometry import CachedLayerField,extract_one_layer,sampled_face_violations
from SupportGenerationCurved.planar_bases import remove_from_field_layer
from SupportGenerationCurved.compatible_export import model_volume
from SupportGenerationVoxel.model_field import TetrahedralVertexField


class PlatformCutRegression(unittest.TestCase):
    def test_false_positive_locator_cell_does_not_extrapolate(self):
        tetra=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        points=np.vstack((tetra,tetra+[3,0,0]))
        volume=pv.UnstructuredGrid([4,0,1,2,3,4,4,5,6,7],np.array([10,10],np.uint8),points)
        volume['scalar']=points@np.array([1.,2.,3.])+np.r_[np.zeros(4),np.full(4,10.)]
        class FalsePositiveLocator:
            def FindCell(self,point):return 0
            def FindCellsWithinBounds(self,bounds,ids):
                ids.InsertNextId(0);ids.InsertNextId(1)
        with tempfile.TemporaryDirectory(prefix='model_lookup_',dir=Path(__file__).resolve().parent) as folder:
            path=Path(folder)/'field.vtu';volume.save(path)
            field=TetrahedralVertexField(path,'scalar');field.locator=FalsePositiveLocator()
            scalar,gradient=field.evaluate_scalars_and_gradients([[3.1,.2,.3]])
            self.assertAlmostEqual(float(scalar[0]),14.4)
            np.testing.assert_allclose(gradient,[[1,2,3]])
            self.assertEqual(field.containing_cell_fallbacks,1)
            with self.assertRaises(ValueError):field.evaluate_scalars([[20.,20.,20.]])

    def test_float32_model_input_contours_in_double_precision(self):
        volume=pv.ImageData(dimensions=(3,3,3),spacing=(2,2,2),origin=(100,40,-10)).to_tetrahedra()
        volume.points=np.asarray(volume.points,dtype=np.float32)
        xyz=np.asarray(volume.points,dtype=float)
        volume['scalar']=xyz[:,0]+.1*xyz[:,1]+.01*xyz[:,2]
        surface=volume.extract_surface(algorithm='dataset_surface').triangulate().clean()
        with tempfile.TemporaryDirectory(prefix='model_precision_',dir=Path(__file__).resolve().parent) as folder:
            path=Path(folder)/'field.vtu';volume.save(path)
            loaded,_=model_volume(path,surface,explicit=path)
            layer=loaded.contour([104.345671],scalars='scalar')
            self.assertEqual(layer.points.dtype,np.float64)
            points=np.asarray(layer.points)
            self.assertLess(float(abs(points[:,0]+.1*points[:,1]+.01*points[:,2]-104.345671).max()),1e-7)

    def test_interpolated_cut_vertex_is_retrimmed(self):
        # Original vertices/midpoints/centroid miss a small nonconvex exclusion.
        # Cutting at Y=.6 introduces a new vertex at its centre.
        surface=pv.PolyData(np.array([[0.,0.,0.],[2.,2.,0.],[0.,2.,0.]]),faces=[3,0,1,2])
        center=np.array([.6,.6,0.])
        geometry=SimpleNamespace(direction=np.array([0.,1.,0.]),plate=0.,
            evaluate=lambda points:.1-np.linalg.norm(np.asarray(points)-center,axis=1))
        settings=dict(centers=[[0.,0.,0.]],radii=[10.],plate=0.,height=.6)
        self.assertFalse(sampled_face_violations(surface,geometry).any())
        cut=remove_from_field_layer(surface.copy(),settings)
        self.assertGreater(float(geometry.evaluate(cut.points).max()),.09)
        with tempfile.TemporaryDirectory(prefix='platform_cut_',dir=Path(__file__).resolve().parent) as folder:
            result=extract_one_layer(geometry,None,1,.5,folder,1.,.1,'surface_scalar',
                planar_base_settings=settings,_prepared=(surface,CachedLayerField(geometry),0,0.,0.))
            checked=pv.read(result['manifest']['file'])
            self.assertGreater(checked.n_cells,0)
            self.assertEqual(result['vertex_bad'],0)
            self.assertEqual(result['centroid_bad'],0)
            self.assertFalse(sampled_face_violations(checked,geometry).any())


if __name__=='__main__':unittest.main()
