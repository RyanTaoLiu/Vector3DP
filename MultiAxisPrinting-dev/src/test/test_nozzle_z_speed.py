"""Generated nozzle-Z limits must preserve XY speed and extrusion amounts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import re
import numpy as np
import pyvista as pv
from utils.generalExport import MachineProfile,export_gcode,load_profile


class NozzleZSpeedTests(TestCase):
    def sample(self):
        mesh=pv.PolyData()
        mesh.points=np.array([[10.,10,.2],[20,10,.2],[20,10,10.2],[30,10,20.2]])
        mesh.lines=np.array([4,0,1,2,3])
        mesh.point_data['Normals']=np.tile([0.,0.,1.],(4,1))
        mesh.point_data['height']=np.full(4,.2)
        mesh.point_data['width']=np.full(4,.5)
        return pv.MultiBlock({'0_0':mesh})

    def test_component_cap_and_vertical_travels_preserve_horizontal_speed_and_extrusion(self):
        with TemporaryDirectory() as folder:
            profile=MachineProfile(print_speed=100,travel_speed=150,max_z_speed=20,max_volumetric_flow=0)
            p=Path(folder)/'capped.gcode';q=Path(folder)/'uncapped.gcode'
            capped=export_gcode(self.sample(),p,profile)
            uncapped=export_gcode(self.sample(),q,profile.model_copy(update=dict(max_z_speed=0)))
            text=p.read_text()
            vertical=[float(re.search(r'F([0-9.]+)',line)[1])/60 for line in text.splitlines() if line.startswith('G0 Z')]
            self.assertTrue(vertical);self.assertLessEqual(max(vertical),20)
            self.assertIn('F9000.000',next(line for line in text.splitlines() if line.startswith('G0 X')))
            printed=[line for line in text.splitlines() if line.startswith('G1 X')]
            speeds=np.array([float(re.search(r'F([0-9.]+)',line)[1])/60 for line in printed])
            self.assertAlmostEqual(speeds[0],100)
            self.assertAlmostEqual(speeds[1],20)
            self.assertAlmostEqual(speeds[2],20*np.sqrt(2),places=5)
            delta=np.diff(self.sample()[0].points,axis=0)
            z=speeds*np.abs(delta[:,2])/np.linalg.norm(delta,axis=1)
            self.assertLessEqual(float(z.max()),20+1e-5)
            self.assertEqual(capped['deposited_volume_mm3'],uncapped['deposited_volume_mm3'])
            self.assertEqual(capped['deposited_filament_mm'],uncapped['deposited_filament_mm'])

    def test_profile_load_sets_nozzle_limit_without_lowering_delta_tower_limits(self):
        root=Path(__file__).resolve().parents[3]/'machine_profiles'
        q5=load_profile(root/'flsun_q5_layer2gcode.json')
        self.assertEqual(q5.max_z_speed,20)
        self.assertIn('M203 X200 Y200 Z200',q5.pre_code)
        self.assertEqual(load_profile(root/'generic_cartesian_fff.json').max_z_speed,5)

    def test_legacy_profile_and_invalid_limit(self):
        self.assertEqual(MachineProfile.model_validate(dict(travel_speed=100)).max_z_speed,5)
        for value in (-1,float('nan'),float('inf')):
            with self.subTest(value=value),self.assertRaises(ValueError):MachineProfile(max_z_speed=value)

    def test_separate_travel_z_limit_does_not_raise_printing_feeds_or_extrusion(self):
        with TemporaryDirectory() as folder:
            profile=MachineProfile(print_speed=100,travel_speed=150,max_z_speed=20,max_volumetric_flow=0)
            a=Path(folder)/'old.gcode';b=Path(folder)/'faster_travel.gcode'
            old=export_gcode(self.sample(),a,profile)
            new=export_gcode(self.sample(),b,profile.model_copy(update=dict(max_z_travel_speed=50)))
            printed=lambda p:[line for line in p.read_text().splitlines() if line.startswith('G1 X')]
            self.assertEqual(printed(a),printed(b))
            self.assertEqual(old['deposited_filament_mm'],new['deposited_filament_mm'])
            vertical=[float(re.search(r'F([0-9.]+)',line)[1])/60 for line in b.read_text().splitlines() if line.startswith('G0 Z')]
            self.assertTrue(vertical);self.assertTrue(all(v==50 for v in vertical))
            self.assertEqual(MachineProfile().max_z_travel_speed,0)
            for value in (-1,float('nan'),float('inf')):
                with self.assertRaises(ValueError):MachineProfile(max_z_travel_speed=value)
