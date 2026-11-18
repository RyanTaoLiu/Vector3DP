"""The existing saved-field/mesh switch is clearly labelled and directly visible."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
from utils.pyqtGraph.parameterPresentation import advanced_parameter_names

class SupportRepairParameterTests(unittest.TestCase):
    def test_choice_is_visible_and_preserves_existing_settings(self):
        parameters=ProjectedModelSupportToolpaths.Parameters
        self.assertNotIn('repair_small_support_holes',advanced_parameter_names(parameters))
        field=parameters.model_fields['repair_small_support_holes']
        self.assertEqual(field.title,'Saved-field support repair')
        self.assertIn('triangle mesh',field.description)
        self.assertTrue(parameters().repair_small_support_holes)
        self.assertFalse(parameters(repair_small_support_holes=False).repair_small_support_holes)

if __name__=='__main__':unittest.main(verbosity=2)
