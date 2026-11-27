"""Compare saved tetrahedral fields on identical source stress cells, without interpolation."""
import base64
import numpy as np
import pyvista as pv
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
from .metrics import gradients, source_pose

MAX_FILE_BYTES = 64*1024*1024


def read_upload(item):
    data = base64.b64decode(item['data'], validate=True)
    if not data or len(data)>MAX_FILE_BYTES:
        raise ValueError('Each VTU must be nonempty and at most 64 MiB.')
    reader = vtkXMLUnstructuredGridReader()
    reader.ReadFromInputStringOn();reader.SetInputString(data);reader.Update()
    mesh = pv.wrap(reader.GetOutput()).copy(deep=True)
    if reader.GetErrorCode() or not mesh.n_cells:
        raise ValueError('Could not read a tetrahedral VTU.')
    if set(mesh.celltypes)!={pv.CellType.TETRA}:
        raise ValueError('Use a first-order tetrahedral VTU, not layers or a surface.')
    if not np.isfinite(mesh.points).all():raise ValueError('Nonfinite mesh coordinates.')
    return mesh


def select_stress(source, direction_name, signed_name, region, top_percent):
    if region not in ('tensile','compressive','all'):raise ValueError('Unknown stress region.')
    top_percent=float(top_percent)
    if not np.isfinite(top_percent) or not 0<top_percent<=100:raise ValueError('Top percentage must be in (0,100].')
    direction=np.asarray(source.cell_data.get(direction_name,[]),float)
    signed=np.asarray(source.cell_data.get(signed_name,[]),float)
    if direction.shape!=(source.n_cells,3) or signed.shape!=(source.n_cells,):
        raise ValueError('Choose existing CELL stress direction (3 components) and signed principal stress arrays on the common FEA volume.')
    length=np.linalg.norm(direction,axis=1)
    eligible=np.isfinite(signed)&np.isfinite(direction).all(axis=1)&(length>1e-12)
    if region=='tensile':eligible&=signed>0
    elif region=='compressive':eligible&=signed<0
    ids=np.flatnonzero(eligible)
    if not len(ids):raise ValueError('No valid stress cells match the selection.')
    cutoff=float(np.percentile(np.abs(signed[ids]),100-top_percent))
    ids=ids[np.abs(signed[ids])>=cutoff]
    return ids,direction[ids]/length[ids,None],dict(region=region,top_percent=top_percent,
        magnitude_cutoff=cutoff,ties_included=True,selected_cells=len(ids),
        direction_array=direction_name,signed_stress_array=signed_name,
        excluded_invalid_stress_cells=int((~(np.isfinite(signed)&np.isfinite(direction).all(axis=1)&(length>1e-12))).sum()))


def angle_summary(normals, directions):
    lengths=np.linalg.norm(normals,axis=1)
    if not np.isfinite(normals).all() or np.any(lengths<=1e-12):
        raise ValueError('Undefined field gradients on selected stress cells; comparison rejected rather than changing the cell selection.')
    normals=normals/lengths[:,None]
    angle=np.degrees(np.arcsin(np.clip(np.abs(np.einsum('ij,ij->i',normals,directions)),0,1)))
    counts,edges=np.histogram(angle,bins=np.linspace(0,90,19))
    return dict(mean_deg=float(angle.mean()),p95_deg=float(np.percentile(angle,95)),
                histogram_counts=counts.tolist(),histogram_edges_deg=edges.tolist(),cells=len(angle))


def compare_fields(source, fields, *, direction_name='abs_max_principal_stress_direction',
                   signed_name='abs_max_principal_stress_signed', region='tensile',top_percent=100,
                   scalar_name='slicer_value',up_axis='Z'):
    if up_axis not in ('X','Y','Z'):raise ValueError('Invalid planar baseline axis.')
    ids,directions,selection=select_stress(source,direction_name,signed_name,region,top_percent)
    results=[];errors=[]
    for label,field in fields:
        try:
            rotation,translation,error=source_pose(source,field)
            if scalar_name not in field.point_data:raise ValueError('Missing POINT scalar '+scalar_name)
            evaluation=field.copy(deep=False)
            evaluation.point_data['slicer_value']=field.point_data[scalar_name]
            normals=gradients(evaluation)[ids]@rotation.T
            results.append(dict(label=label,**angle_summary(normals,directions),
                rigid_pose_error_mm=error,collision_status='Not checked in this comparison'))
        except (ValueError,TypeError,np.linalg.LinAlgError) as error:
            errors.append(dict(label=label,error=str(error)))
    normal=np.eye(3)[{'X':0,'Y':1,'Z':2}[up_axis]]
    baseline=dict(label='Planar +'+up_axis,**angle_summary(np.tile(normal,(len(ids),1)),directions),
                  collision_status='Not checked in this comparison',baseline=True)
    return dict(format='map.saved-field-comparison.v1',selection=selection,baseline=baseline,results=results,errors=errors,
        method='Equal-cell stress tangency error asin(abs(unit gradient dot unit stress direction)). Lower is better. Piecewise-linear tetrahedral gradients; no stress projection or interpolation. Proper rigid poses are mapped to the source frame; changed scale, mesh/cell identities or nonrigid geometry are rejected.',
        limits=['Stress alignment is not a mechanical strength test.','This page does not run collision or support checks. Unknown collision status is not zero.','These are gradients of saved VTU scalars, not direct neural derivative evaluations.'])


def compare_uploads(payload):
    source=read_upload(payload['source']);fields=payload.get('fields',[])
    if not 1<=len(fields)<=12:raise ValueError('Load between 1 and 12 saved field VTUs.')
    meshes=[];errors=[]
    for item in fields:
        label=str(item.get('name','Field'))[:150]
        try:meshes.append((label,read_upload(item)))
        except (ValueError,TypeError,KeyError) as error:errors.append(dict(label=label,error=str(error)))
    result=compare_fields(source,meshes,**payload.get('options',{}))
    result['errors']=errors+result['errors']
    return result
