"""Interpolate top/bottom surface meshes directly, without tetrahedra."""
from typing import Literal
from pathlib import Path
from utils.sessionStorage import job_folder
from datetime import datetime
from uuid import uuid4
from pydantic import BaseModel,ConfigDict,Field
from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType
from utils.globalVars import BASE_DIR


class DirectGuideSlicer(AlgorithmBase):
    class Parameters(BaseModel):
        model_config=ConfigDict(allow_inf_nan=False,validate_default=True)
        build_normal: Literal['Z','Y','X']=Field(default='Z',title='Build direction',description='Use Z for the course model. Guides must be single-valued height surfaces along this direction.')
        sliceThickness: float=Field(default=.2,gt=0,title='Maximum layer gap (mm)',description='Maximum separation along the build direction. Layers directly interpolate corresponding top/bottom positions.')
        first_layer_mm: float=Field(default=.2,gt=0,title='First offset at thickest point (mm)')
        needRemesh: bool=Field(default=True,title='Remesh layers')
        adaptive_tessellation: bool=Field(default=True,title='Adaptive surface tessellation',description='Keep large facets in flat regions; preserve curved detail within the deviation budget. Disable for uniform edge-length remeshing.')
        remeshDeviation: float=Field(default=.005,gt=0,title='Geometry deviation (mm)')
        targetEdgeLength: float=Field(default=.25,gt=0,title='Uniform edge size (mm)')
        remeshIterations: int=Field(default=5,ge=1,le=30,title='Uniform remesh iterations',json_schema_extra={'advanced':True})
        max_layers: int=Field(default=5000,ge=1,le=100000,title='Maximum layers',json_schema_extra={'advanced':True})
        output_folder: Path=Field(default_factory=lambda: job_folder('interpolation_jobs'),title='Results folder',json_schema_extra={'fileMode':'Directory','advanced':True})

    @classmethod
    def configure_dialog(cls,widget):
        root=widget.param_root
        def refresh(*_):
            uniform=root.child('needRemesh').value() and not root.child('adaptive_tessellation').value()
            root.child('targetEdgeLength').setOpts(enabled=uniform);root.child('remeshIterations').setOpts(enabled=uniform)
        for key in ('needRemesh','adaptive_tessellation'):root.child(key).sigValueChanged.connect(refresh)
        refresh()

    def run(self,params,**kwargs):
        from utils.directGuideLayers import make_layers
        import json
        import pyvista as pv
        source=kwargs['mesh'].pv_mesh
        result=make_layers(source,params,self.progress_changed.emit)
        from utils.layerHeight import stamp_layer_height
        stamp_layer_height(result,params.sliceThickness,'Requested maximum guide-interpolation layer gap')
        job=params.output_folder.resolve()/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]);job.mkdir(parents=True)
        model=job/('model.vtu' if isinstance(source,pv.UnstructuredGrid) else 'model.vtp');source.save(model)
        from utils.bambuExport import store_export_path
        store_export_path(result,'interpolation_model_source',model)
        result.save(job/'layers.vtm')
        (job/'settings.json').write_text(params.model_dump_json(indent=2),encoding='utf-8')
        print('[Direct guide interpolation] Saved layers and matching model: '+str(job),flush=True)
        return result
    @classmethod
    def name(cls):return 'DirectGuideSlicer'
    @classmethod
    def introduction(cls):return 'Interpolate the model’s top and bottom surfaces directly. No TetGen, volume field or neural training is needed.'
    @classmethod
    def help(cls):return ('Select the embossed surface model. Its own underside and upper surface are always used; no separate guide files are needed. Orient the thin direction along Build direction. '
        'The projected top/bottom triangulations establish a shared correspondence while retaining the model footprint and through-holes. '
        'Maximum layer gap and waypoint spacing are separate controls. Adaptive tessellation coarsens flat areas while retaining features within the sampled geometry budget. '
        'For Z-up height-field layers, Automatic model toolpaths use Projected + Fixed-axis. Keep Reduce redundant waypoints on for compact paths and printer files.')
    @classmethod
    def inputMeshTypes(cls):return [meshType.POLY,meshType.TETRA,meshType.MIXED]
    @classmethod
    def inputFieldTypes(cls):return None
