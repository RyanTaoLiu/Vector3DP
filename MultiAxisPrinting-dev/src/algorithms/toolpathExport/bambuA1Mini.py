"""A1 mini preset using the shared single-nozzle Bambu export pipeline."""
from pathlib import Path
from typing import Literal
from pydantic import Field
from algorithms.toolpathExport.bambuA1 import BambuA1Export,_A1,_JOBS


class BambuA1MiniExport(BambuA1Export):
    class Parameters(BambuA1Export.Parameters):
        printer_model: Literal['Bambu Lab A1 mini'] = Field(default='Bambu Lab A1 mini',
            title='Printer model',json_schema_extra={'advanced':True})
        output_file: Path = Field(default=_JOBS/'bambu_exports/A1MiniJob.gcode.3mf',title='Save 3MF as',
            json_schema_extra={'fileMode':'AnyFile','acceptMode':'AcceptSave','nameFilter':'Bambu G-code 3MF (*.gcode.3mf);;3MF (*.3mf)',
                               'windowTitle':'Save Bambu A1 mini 3MF as'})
        reference_3mf: Path = Field(default=_A1/'reference/A1mini_sample.gcode.3mf',title='A1 mini material / startup reference',
            description='A1 mini single-material G-code 3MF supplying its own startup, shutdown and temperatures. Bundled default: 0.4 mm nozzle, PLA, Textured PEI Plate.',
            json_schema_extra={'fileMode':'ExistingFile','nameFilter':'Bambu G-code 3MF (*.gcode.3mf)'})
        center_on_plate: bool = Field(default=True,title='Center on A1 mini plate',
            description='Center selected paths at X90 Y90 on the 180 x 180 mm plate. If off, preserve model XY relative to plate center.')

    @classmethod
    def name(cls):return 'Bambu A1 mini 3MF'

    @classmethod
    def introduction(cls):return 'Export fixed-axis model/support paths to a single-material A1 mini G-code 3MF using its 180 mm build volume and A1 mini startup reference.'

    @classmethod
    def help(cls):
        return ('Uses the same path, extrusion, travel and verification pipeline as Bambu A1, with A1 mini-specific startup/shutdown, plate centering, probing and 180 mm build limits. '
                'The startup reference must identify Bambu Lab A1 mini. Select your generated toolpath collection; source platform bases and Z are preserved. '
                'Inspect the exported file in Bambu Studio before printing.')
