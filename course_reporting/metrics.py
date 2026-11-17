"""Evaluate actual saved arrays; never infer numerical results from filenames."""
import hashlib
import json
import numpy as np
import pyvista as pv

EVALUATION_VERSION='course-pl-tetra-v1'


def leaves(mesh):
    if isinstance(mesh,pv.MultiBlock):
        for block in mesh:
            if block is not None:yield from leaves(block)
    elif mesh is not None:
        yield mesh


def fingerprint(mesh,field=False):
    """Semantic arrays, independent of VTK serialization and scene names."""
    digest=hashlib.sha256()
    def array(value,kind):
        value=np.ascontiguousarray(value,dtype=kind)
        digest.update(str(value.shape).encode());digest.update(value.tobytes())
    for block in leaves(mesh):
        digest.update(type(block).__name__.encode())
        array(block.points,'<f8')
        for name in ('cells','faces','lines'):
            if hasattr(block,name):array(getattr(block,name),'<i8')
        if field:
            if 'slicer_value' not in block.point_data:raise ValueError('The selected field needs point scalar slicer_value.')
            array(block.point_data['slicer_value'],'<f8')
    return digest.hexdigest()


def gradients(field):
    if not isinstance(field,pv.UnstructuredGrid) or set(field.celltypes)!={pv.CellType.TETRA}:
        raise ValueError('Field evaluation requires a first-order tetrahedral volume.')
    scalar=np.asarray(field.point_data.get('slicer_value',[]),float)
    if scalar.shape!=(field.n_points,) or not np.isfinite(scalar).all() or np.ptp(scalar)<=1e-12:
        raise ValueError('The selected volume needs a finite, varying point scalar slicer_value.')
    tetra=field.cells_dict[pv.CellType.TETRA];p=np.asarray(field.points,float)[tetra]
    try:g=np.linalg.solve(p[:,1:]-p[:,:1],(scalar[tetra[:,1:]]-scalar[tetra[:,:1]])[...,None])[...,0]
    except np.linalg.LinAlgError as exc:raise ValueError('Degenerate tetrahedra prevent field evaluation.') from exc
    return g


def source_pose(source,field):
    if source.n_points!=field.n_points or not np.array_equal(source.cells,field.cells):
        raise ValueError('The selected case needs the same starter mesh/cell identities for common evaluation.')
    a=np.asarray(source.points,float);b=np.asarray(field.points,float)
    ac=a.mean(axis=0);bc=b.mean(axis=0)
    u,_,vt=np.linalg.svd((a-ac).T@(b-bc));rotation=u@vt
    if np.linalg.det(rotation)<0:u[:,-1]*=-1;rotation=u@vt
    translation=bc-ac@rotation
    error=float(np.linalg.norm(a@rotation+translation-b,axis=1).max())
    if error>1e-4:raise ValueError('The selected field geometry differs from this case starter model.')
    return rotation,translation,error


def evaluate_field(field,source=None,model=None):
    g=gradients(field);geometry=source if source is not None else field
    result=dict(points=field.n_points,cells=field.n_cells,evaluation_version=EVALUATION_VERSION,
        scalar_range=[float(field['slicer_value'].min()),float(field['slicer_value'].max())])
    if source is not None:
        rotation,translation,error=source_pose(source,field);g=g@rotation.T
        result['source_pose']=dict(rotation=rotation.tolist(),translation_mm=translation.tolist(),maximum_error_mm=error)
    lengths=np.linalg.norm(g,axis=1);valid=np.isfinite(g).all(axis=1)&(lengths>1e-12)
    n=g/np.maximum(lengths[:,None],1e-15)
    result['undefined_cell_normals']=int((~valid).sum())
    direction=geometry.cell_data.get('abs_max_principal_stress_direction')
    signed=geometry.cell_data.get('abs_max_principal_stress_signed')
    if direction is not None and signed is not None:
        d=np.asarray(direction,float);s=np.asarray(signed,float);dn=np.linalg.norm(d,axis=1)
        use=valid&np.isfinite(d).all(axis=1)&np.isfinite(s)&(s>0)&(dn>1e-12)
        if use.any():
            error=np.degrees(np.arcsin(np.clip(np.abs(np.einsum('ij,ij->i',n[use],d[use]))/dn[use],0,1)))
            result.update(tensile_cell_count=int(use.sum()),mean_alignment_error_deg=float(error.mean()),
                p95_alignment_error_deg=float(np.percentile(error,95)))
    if model=='T' and source is not None:
        centers=source.cell_centers().points;angles=[]
        for x in (-40.,40.):
            use=valid&(np.abs(centers[:,0]-x)<=5)&(np.linalg.norm(n[:,1:],axis=1)>1e-8)
            if signed is not None:use&=np.asarray(signed)>0
            if not use.any():break
            angle=np.arctan2(n[use,1],n[use,2]);angles.append(np.angle(np.mean(np.exp(2j*angle))))
        if len(angles)==2:result['arm_plane_mismatch_deg']=float(abs(np.degrees(np.angle(np.exp(1j*(angles[1]-angles[0]))))/2))
    if model=='Fertility' and source is not None:
        surface=source.extract_surface(algorithm=None,pass_cellid=True).triangulate()
        owners=np.asarray(surface.cell_data['vtkOriginalCellIds'],int)
        triangle=np.asarray(surface.points,float)[surface.faces.reshape(-1,4)[:,1:]];centers=triangle.mean(axis=1)
        cross=np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0])
        cross[np.einsum('ij,ij->i',cross,source.cell_centers().points[owners]-centers)>0]*=-1
        area=np.linalg.norm(cross,axis=1)/2;normal=cross/np.maximum((2*area)[:,None],1e-15)
        angle=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',normal,n[owners]),-1,1)))
        eligible=centers[:,1]>source.bounds[2]+2;failed=(angle>132)|~valid[owners]
        result.update(support_angle_limit_deg=132.,excluded_base_band_mm=2.,
            support_violating_area_fraction=float(area[eligible&failed].sum()/area[eligible].sum()))
    return result


def evaluate_layers(layers):
    blocks=list(leaves(layers));result=dict(layer_count=len(blocks),layer_points=sum(b.n_points for b in blocks),
        layer_triangles=sum(b.n_cells for b in blocks))
    audits=[]
    for block in blocks:
        if 'remesh_audit' in block.field_data:
            try:audits.append(json.loads(str(block.field_data['remesh_audit'][0])))
            except (ValueError,IndexError):pass
    result['audited_remeshed_layers']=len(audits)
    return result


def evaluate_toolpaths(paths):
    points=segments=0;length=0.;heights=[];unresolved=0;zero_heights=0
    for block in leaves(paths):
        points+=block.n_points
        lines=np.asarray(block.lines,int) if hasattr(block,'lines') else np.empty(0,int)
        cursor=0
        while cursor<len(lines):
            count=lines[cursor];ids=lines[cursor+1:cursor+1+count];cursor+=count+1
            segments+=max(0,count-1);length+=float(np.linalg.norm(np.diff(block.points[ids],axis=0),axis=1).sum())
        for name in ('height','layer_height','extrusion_height'):
            if name in block.point_data:
                values=np.asarray(block.point_data[name],float);heights.extend(values[np.isfinite(values)&(values>0)].tolist());zero_heights+=int((values==0).sum());break
        for name in ('unresolved','height_unresolved'):
            if name in block.point_data:unresolved+=int(np.count_nonzero(block.point_data[name]));break
    result=dict(toolpath_points=int(points),extrusion_segments=int(segments),extrusion_length_mm=length)
    if heights:result.update(normal_height_mean_mm=float(np.mean(heights)),normal_height_p95_mm=float(np.percentile(heights,95)))
    if 'unresolved_height_points' in paths.field_data:
        result['recorded_unresolved_height_points']=int(paths.field_data['unresolved_height_points'][0])
    if heights or zero_heights:result['zero_height_points']=zero_heights
    # Absence of a flag array does not establish zero unresolved heights.
    if any(any(k in b.point_data for k in ('unresolved','height_unresolved')) for b in leaves(paths)):
        result['unresolved_height_points']=unresolved
    return result
