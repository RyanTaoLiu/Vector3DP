"""Exact modal/motion behavior for common-format move parsing shortcuts."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

COMMON = Path(__file__).resolve().parents[3] / 'standalone_bambu_layer_slicer/common'
sys.path.insert(0, str(COMMON))
import assemble_layer_paths as core


TEXT = ''';role: boundary_loop
G90
G1 X0.00000 Y0.00000 Z0.20000 E0.00000 F9000.00000
G1 X1.00000 Y0.00000 Z0.25000 E0.12345 F3600.00000
G1 X2 Y0 Z0.3 E0.10000
;role: sparse_infill
;jump
G1 X14 Y2 Z0.4 E0 F9000
G1 X15 Y2 Z0.35 E0.2 F4000
G91
G1 X1 Y0 Z0.05 E0.1 F4000
G1 X1 E0.1
G90
G1 X16 Y3 Z0.5 E0.12 F3000 ; F999 X99
G1 Y3 X17 Z0.45 E0.2 F2800
G1 X18 Y3 Z0.4 E0.2 F2800 F2900
G1 X19 Y3 Z0.4 E0.1 F3000
'''


class A1LoopAccelerationTests(unittest.TestCase):
    def setUp(self):
        self.snippet = core.Snippet(Path('4_0.gcode'), 4, 0, 0, 0)

    def test_canonical_parser_matches_original_word_captures_and_rejects_other_forms(self):
        for text in ('G1 X-0.00000 Y2 Z3 E0.12345 F3600.00000',
                     '\tG0\tX1 Y-2.5 Z3  F9000 ', 'G1 X1 Y2 Z3', 'G1 X1 Y2 Z3 E0'):
            parsed = core._EXPLICIT_MOVE_RE.fullmatch(text)
            self.assertIsNotNone(parsed)
            for index, pattern in enumerate((core.X_WORD_RE, core.Y_WORD_RE, core.Z_WORD_RE,
                                              core.E_WORD_RE, core.F_WORD_RE), 1):
                expected = pattern.search(text)
                self.assertEqual(parsed[index], expected[1] if expected else None)
        for text in ('G1 Y2 X1 Z3 E1', 'G1 X1 Y2 Z3 E1 F2 F3',
                     'G1 X1 Y2 Z3 E1 ; X99', 'G1 X+1 Y2 Z3', 'G1 X.1 Y2 Z3',
                     'G1 X1e2 Y2 Z3', 'G10 X1 Y2 Z3', 'G1 E1 F2'):
            self.assertIsNone(core._EXPLICIT_MOVE_RE.fullmatch(text))

    def test_feedrates_match_fallback_for_modes_roles_rounding_and_feature_combinations(self):
        settings = [dict(remaining_layer_feedrate=3600.123456),
                    dict(remaining_layer_feedrate_multiplier=.812345),
                    dict(remaining_layer_feedrate=0.),
                    dict(role_feedrates={'boundary_loop': 3500., 'sparse_infill': 2700.123456},
                         role_accelerations={'boundary_loop': 500., 'sparse_infill': 400.}),
                    dict(remaining_layer_feedrate=3600., enable_slope_feedrate_limit=True,
                         slope_feedrate_limits=[{'slope': .01, 'feedrate': 2100.}]),
                    dict(remaining_layer_feedrate=3600., enable_raster_after_zigzag_feedrate_limit=True,
                         raster_after_zigzag_feedrate=2000., raster_zigzag_min_reversals=1),
                    dict(remaining_layer_feedrate=3600., enable_raster_after_fraction_feedrate_limit=True,
                         raster_after_fraction_feedrate=1900., raster_after_min_extrusion_moves=1),
                    dict(remaining_layer_feedrate=3600., bottom_layer_count=5,
                         role_feedrates={'base_layer': 1800.})]
        for config in settings:
            with self.subTest(config=config):
                expected = None
                with patch.object(core, '_EXPLICIT_MOVE_RE', Mock(fullmatch=lambda text: None)):
                    expected = core.maybe_rewrite_snippet_feedrates(TEXT, self.snippet, deepcopy(config), False, 3, 10)
                actual = core.maybe_rewrite_snippet_feedrates(TEXT, self.snippet, deepcopy(config), False, 3, 10)
                self.assertEqual(actual, expected)

    def test_long_jumps_keep_pressure_wipes_relative_modes_and_final_motion_state(self):
        for pressure_wipe in (False, True):
            config = dict(lift_on_long_travel=True, long_travel_min_distance=3., layer_change_z_hop=5.,
                          long_travel_pressure_wipe_only=pressure_wipe, long_travel_pressure_wipe_distance=1.,
                          long_travel_pressure_wipe_retract=.38, long_travel_pressure_relief=.02,
                          sparse_infill_jump_requires_tag=True)
            results = []
            for fast in (False, True):
                state = core.MotionState(0., 0., .2)
                state.print_path.extend([(0., 0., .2), (1., 0., .2)])
                debt = {0: .15}
                if fast:
                    result = core.maybe_rewrite_long_jumps(TEXT, config, state, .5, self.snippet, debt, 500.)
                else:
                    with patch.object(core, '_EXPLICIT_MOVE_RE', Mock(fullmatch=lambda text: None)):
                        result = core.maybe_rewrite_long_jumps(TEXT, config, state, .5, self.snippet, debt, 500.)
                results.append((result, state, debt))
            self.assertEqual(results[0], results[1])
            self.assertTrue(results[0][0][1])

    def test_disabled_slope_and_raster_features_do_not_compute_motion_geometry(self):
        with patch.object(core.math, 'hypot', side_effect=AssertionError('unused geometry')):
            core.maybe_rewrite_snippet_feedrates(TEXT, self.snippet,
                dict(remaining_layer_feedrate=3600.), False, 3, 10)


if __name__ == '__main__':
    unittest.main()
