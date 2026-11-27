"""Named TetGen controls with lossless migration of earlier raw switch settings."""
from decimal import Decimal
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require
from utils.meshType import meshType

_NUMBER=r'(?:\d+(?:\.\d*)?|\.\d+)'
_KNOWN=re.compile(r'p(?:q(?P<ratio>'+_NUMBER+r')(?:/(?P<angle>'+_NUMBER+r'))?)?(?:a(?P<volume>'+_NUMBER+r'))?(?P<boundary>Y)?')

def migrate_parameters(values):
    """Only translate fully understood commands. Keep other commands verbatim."""
    if not isinstance(values,dict):return values
    data=dict(values)
    if 'mode' in data or 'cmd' not in data:return data
    command=data['cmd']
    match=_KNOWN.fullmatch(command) if isinstance(command,str) else None
    if match:
        v=match.groupdict();ratio=float(v['ratio']) if v['ratio'] else 1.2
        angle=float(v['angle']) if v['angle'] else 0.
        # Values outside the named editor's range must also remain lossless.
        if ratio>1 and 0<=angle<90:
            migrated=dict(mode='Named controls',maximum_volume=float(v['volume']) if v['volume'] else 0.,
                quality=v['ratio'] is not None,radius_edge_ratio=ratio,minimum_dihedral=angle,
                preserve_boundary=bool(v['boundary']),cmd='')
            migrated.update({k:v for k,v in data.items() if k!='cmd'})
            return migrated
    data['mode']='Custom switches'
    return data

def number(value):
    # TetGen switch scanning need not interpret exponent notation as a number.
    result=format(Decimal(str(value)),'f')
    return result.rstrip('0').rstrip('.') if '.' in result else result

class TetrahedronGenerator(AlgorithmBase):
    class Parameters(BaseModel):
        model_config=ConfigDict(allow_inf_nan=False,validate_default=True)
        maximum_volume: float=Field(default=1.,ge=0,title='Max tet volume (mm³)',
            description='Maximum volume constraint, not an edge length or a uniform-size guarantee. 0 disables the volume bound. Boundary preservation can prevent full refinement.')
        quality: bool=Field(default=True,title='Improve element quality',description='Enable TetGen quality refinement (q).')
        preserve_boundary: bool=Field(default=False,title='Preserve surface facets',
            description='Prevent splitting input facets (Y). Off allows quality refinement to subdivide facets while retaining the surface geometry.')
        radius_edge_ratio: float=Field(default=1.2,gt=1,title='Radius-edge ratio limit',
            description='Quality bound (q); smaller values request stricter quality and potentially more elements. Used only when quality refinement is enabled.')
        minimum_dihedral: float=Field(default=10.,ge=0,lt=90,title='Min dihedral angle (°)',
            description='Quality target in degrees (q second number). 0 imposes no positive angle target; used only with quality refinement.')
        mode: Literal['Named controls','Custom switches']=Field(default='Named controls',title='Configuration mode',
            description='Named controls build switches automatically. Custom switches replace ALL named controls, for older or expert configurations.')
        cmd: str=Field(default='',title='Custom switches override',
            description='Only used in Custom switches mode. Retains unsupported legacy settings verbatim; no flags are silently discarded.')

        @model_validator(mode='before')
        @classmethod
        def migrate_legacy(cls,value):return migrate_parameters(value)

        @model_validator(mode='after')
        def validate_custom(self):
            if self.mode=='Custom switches' and (not self.cmd.strip() or any(c in self.cmd for c in '\r\n\x00')):
                raise ValueError('Custom TetGen switches must be a nonempty single-line string.')
            return self

        @classmethod
        def migrate_saved_parameters(cls,value):return migrate_parameters(value)

        def switches(self):
            if self.mode=='Custom switches':return self.cmd
            result='p'
            if self.quality:result+='q'+number(self.radius_edge_ratio)+'/'+number(self.minimum_dihedral)
            if self.maximum_volume>0:result+='a'+number(self.maximum_volume)
            if self.preserve_boundary:result+='Y'
            return result

    @classmethod
    def configure_dialog(cls,widget):
        root=widget.param_root
        def refresh(*_):
            named=root.child('mode').value()=='Named controls'
            for key in ('maximum_volume','quality','preserve_boundary'):
                root.child(key).setOpts(enabled=named)
            for key in ('radius_edge_ratio','minimum_dihedral'):
                root.child(key).setOpts(enabled=named and root.child('quality').value())
            root.child('cmd').setOpts(enabled=not named)
            if not named:
                widget.intro.setText('Custom TetGen switches are active (see Advanced). Named volume and quality controls are ignored.')
            else:
                widget.intro.setText(cls.introduction())
        root.child('mode').sigValueChanged.connect(refresh)
        root.child('quality').sigValueChanged.connect(refresh)
        refresh()

    def lazyimport(self):require(globals(),tetgen='tetgen')
    def run(self,params,**kwargs):
        switches=params.switches()
        print('TetGen switches: '+switches,flush=True)
        tet=tetgen.TetGen(kwargs['mesh'].pv_mesh)
        tet.tetrahedralize(switches=switches)
        result=tet.grid
        from utils.tetraQuality import quality_report,record_quality
        report=quality_report(result);record_quality(result,report)
        if report['severely_thin_tetrahedra']:
            print(f"[TetGen] {report['severely_thin_tetrahedra']} elements have dihedral angles below 1 degree; inspect the surface facets and quality settings before FEA.",flush=True)
        result.field_data['tetgen_switches']=[switches]
        volumes=result.compute_cell_sizes(length=False,area=False,volume=True).cell_data['Volume']
        actual_max=float(max(volumes,default=0.))
        result.field_data['tetgen_maximum_volume_actual']=[actual_max]
        if params.mode=='Named controls' and params.maximum_volume>0:
            exceeded=int((volumes>params.maximum_volume*(1+1e-8)).sum())
            result.field_data['tetgen_volume_bound_exceeded']=[exceeded]
            if exceeded:
                print(f'[TetGen] {exceeded} elements exceed requested volume {params.maximum_volume:g} mm³; achieved maximum {actual_max:g} mm³. Inspect mesh quality and boundary-preservation settings.',flush=True)
        return result
    @classmethod
    def name(cls):return 'Tetgen' # Historical saved-settings key.
    @classmethod
    def introduction(cls):return 'Generate a tetrahedral volume from a surface mesh using named size and quality controls. Assumes coordinates in millimetres; returns inspectable tetrahedra.'
    @classmethod
    def help(cls):
        return ('Named controls assemble the TetGen switches internally: p uses the surface boundary, q sets quality, a limits tetrahedron volume, and Y preserves boundary facets. '
            'Defaults use pq1.2/10a1: maximum volume 1 mm³, radius-edge ratio 1.2, dihedral target 10 degrees, and boundary subdivision allowed. '
            'A volume bound is not uniform edge length; preserving facets can limit refinement. Inspect the returned tetrahedra. '
            'Advanced contains quality thresholds and a Custom switches mode for older/expert settings. In that mode all named controls are ignored. '
            'Resolved switches are printed and saved on the result. Documentation: https://tetgen.pyvista.org/api.html')
    @classmethod
    def inputMeshTypes(cls):return meshType.POLY
    @classmethod
    def inputFieldTypes(cls):return None
