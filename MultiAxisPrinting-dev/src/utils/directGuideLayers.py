"""Direct, piecewise-linear height-surface interpolation; no volume mesher.

The common projected triangulation overlays both guide meshes, so different
vertex counts do not imply a nearest-vertex correspondence. Geometry is kept
in a local (u,v,height) frame until the finished layers are returned.
"""
import json
import numpy as np
import pyvista as pv
import shapely
from shapely import STRtree


def frame(axis):
    return {'Z':np.eye(3),'Y':np.array([[1,0,0],[0,0,1],[0,-1,0]]),
            'X':np.array([[0,0,1],[1,0,0],[0,1,0]])}[axis]


def triangles(mesh):return mesh.faces.reshape(-1,4)[:,1:]


def surface(value,label):
    mesh=getattr(value,'pv_mesh',value)
    if not isinstance(mesh,pv.DataSet) or not mesh.n_cells:raise ValueError('Select a nonempty '+label+' surface.')
    mesh=mesh.extract_surface(algorithm=None).triangulate().clean(tolerance=0.,absolute=True)
    if not mesh.faces.size or not np.isfinite(mesh.points).all():raise ValueError(label+' must contain finite triangles.')
    return mesh


def coarsen(mesh,budget,reduction=.9):
    """Keep large flat facets; retain the original when simplification is unsafe."""
    if mesh.n_cells<100:return mesh.copy(deep=True),dict(applied=False,reason='Already small')
    from utils.slicingRemesh import audit_module
    checker=audit_module();errors=[]
    for fraction in (.9,.5):
        try:
            print(f'[Direct interpolation] Simplifying {mesh.n_cells} faces ({fraction:.0%})',flush=True)
            import pymeshlab
            ms=pymeshlab.MeshSet();ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(mesh.points,dtype=float),face_matrix=triangles(mesh)))
            ms.meshing_decimation_quadric_edge_collapse(targetfacenum=max(4,int(mesh.n_cells*(1-fraction))),
                preserveboundary=True,preservenormal=True,preservetopology=True,planarquadric=True,boundaryweight=100.)
            current=ms.current_mesh();f=current.face_matrix()
            candidate=pv.PolyData(current.vertex_matrix(),np.column_stack((np.full(len(f),3),f)).ravel())
            print(f'[Direct interpolation] Checking {candidate.n_cells} simplified faces',flush=True)
            audit=checker.audit(np.asarray(mesh.points),triangles(mesh),np.asarray(candidate.points),triangles(candidate),budget)
            return candidate,dict(applied=True,input_faces=mesh.n_cells,output_faces=candidate.n_cells,audit=audit)
        except (ValueError,RuntimeError) as error:
            errors.append(str(error));print('[Direct interpolation] Retaining source detail: '+str(error),flush=True)
    return mesh.copy(deep=True),dict(applied=False,reason='Retained source detail',attempts=errors,input_faces=mesh.n_cells,output_faces=mesh.n_cells)


class HeightGuide:
    def __init__(self,mesh,label,tolerance):
        self.mesh=mesh;self.label=label;self.tolerance=tolerance
        self.xyz=np.asarray(mesh.points,dtype=float)[triangles(mesh)]
        self.xy=self.xyz[:,:,:2]
        a=self.xy[:,1]-self.xy[:,0];b=self.xy[:,2]-self.xy[:,0]
        determinant=a[:,0]*b[:,1]-a[:,1]*b[:,0]
        valid=np.abs(determinant)>1e-14
        self.xyz=self.xyz[valid];self.xy=self.xy[valid];self.det=determinant[valid]
        self.faces=triangles(mesh)[valid]
        if not len(self.xy):raise ValueError(label+' is vertical in this build direction. Choose its height-facing surface.')
        self.polygons=shapely.polygons(self.xy);self.tree=STRtree(self.polygons)
        vertices=np.asarray(mesh.points,dtype=float)
        design=np.column_stack((vertices[:,:2],np.ones(len(vertices))))
        coefficients=np.linalg.lstsq(design,vertices[:,2],rcond=None)[0]
        self.plane_deviation=float(np.max(np.abs(design@coefficients-vertices[:,2])))
        self.plane=coefficients if self.plane_deviation<=min(tolerance*.1,1e-5) else None

    def evaluate(self,points):
        points=np.asarray(points,float).reshape(-1,2);heights=np.empty(len(points))
        if self.plane is not None:
            return np.column_stack((points,np.ones(len(points))))@self.plane
        for start in range(0,len(points),20000):
            xy=points[start:start+20000];pairs=self.tree.query(shapely.points(xy))
            low=np.full(len(xy),np.inf);high=np.full(len(xy),-np.inf)
            if pairs.size:
                ids,faces=pairs;tri=self.xy[faces];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0];q=xy[ids]-tri[:,0]
                beta=(q[:,0]*b[:,1]-q[:,1]*b[:,0])/self.det[faces]
                gamma=(a[:,0]*q[:,1]-a[:,1]*q[:,0])/self.det[faces]
                good=(beta>=-1e-7)&(gamma>=-1e-7)&(beta+gamma<=1+1e-7)
                ids=ids[good];faces=faces[good];beta=beta[good];gamma=gamma[good]
                z=self.xyz[faces,0,2]+beta*(self.xyz[faces,1,2]-self.xyz[faces,0,2])+gamma*(self.xyz[faces,2,2]-self.xyz[faces,0,2])
                np.minimum.at(low,ids,z);np.maximum.at(high,ids,z)
            missing=~np.isfinite(low)
            if missing.any():
                # Roundoff at a shared projected boundary may miss the bbox query.
                nearest=self.tree.nearest(shapely.points(xy[missing]))
                snapped=shapely.get_coordinates(shapely.shortest_line(shapely.points(xy[missing]),self.polygons[nearest]))[1::2]
                if len(snapped)!=missing.sum() or np.max(np.linalg.norm(snapped-xy[missing],axis=1),initial=0)>1e-7:
                    raise ValueError(self.label+' guide does not cover the model/other guide footprint.')
                tri=self.xy[nearest];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0];q=snapped-tri[:,0]
                beta=(q[:,0]*b[:,1]-q[:,1]*b[:,0])/self.det[nearest]
                gamma=(a[:,0]*q[:,1]-a[:,1]*q[:,0])/self.det[nearest]
                low[missing]=self.xyz[nearest,0,2]+beta*(self.xyz[nearest,1,2]-self.xyz[nearest,0,2])+gamma*(self.xyz[nearest,2,2]-self.xyz[nearest,0,2])
                high[missing]=low[missing]
            if np.any(high-low>max(self.tolerance,1e-5)):
                raise ValueError(self.label+' has overlapping heights. Direct interpolation requires single-valued guides in the chosen direction.')
            heights[start:start+len(xy)]=(low+high)*.5
        return heights


def polygon_triangles(polygons,convex=False):
    polygons=np.asarray(polygons,dtype=object).reshape(-1)
    polygons=polygons[(shapely.get_type_id(polygons)==3)&(shapely.area(polygons)>1e-14)]
    if not len(polygons):return np.empty((0,3,2))
    if not convex:
        polygons=shapely.get_parts(shapely.constrained_delaunay_triangles(polygons))
    counts=shapely.get_num_coordinates(polygons);coords=shapely.get_coordinates(polygons);offsets=np.r_[0,np.cumsum(counts[:-1])]
    output=[]
    for count in np.unique(counts):
        chosen=offsets[counts==count]
        for j in range(1,int(count)-2):output.append(coords[np.column_stack((chosen,chosen+j,chosen+j+1))])
    return np.concatenate(output) if output else np.empty((0,3,2))


def common_mesh(bottom,top):
    # A planar underside (within the recorded fit budget) needs no overlay.
    # Retain the top mesh's
    # own triangulation after checking that every triangle fits its footprint.
    # This also avoids quadratic intersections with long planar base triangles.
    if bottom.plane is not None:
        footprint=shapely.union_all(bottom.polygons)
        footprint=shapely.buffer(footprint,1e-8);shapely.prepare(footprint)
        if np.all(shapely.covers(footprint,top.polygons)):
            print('[Direct interpolation] Using planar-bottom correspondence',flush=True)
            return np.asarray(top.mesh.points)[:,:2].copy(),top.faces.copy()
    output=[]
    for start in range(0,len(top.polygons),8192):
        batch=top.polygons[start:start+8192];pairs=bottom.tree.query(batch,predicate='intersects')
        if pairs.size:
            cut=shapely.intersection(batch[pairs[0]],bottom.polygons[pairs[1]])
            output.append(polygon_triangles(cut,convex=True))
    if not output:raise ValueError('The top and bottom guide footprints do not overlap.')
    cells=np.concatenate(output);flat=cells.reshape(-1,2)
    _,first,inverse=np.unique(np.round(flat,9),axis=0,return_index=True,return_inverse=True)
    xy=flat[first];faces=inverse.reshape(-1,3)
    a=xy[faces[:,1]]-xy[faces[:,0]];b=xy[faces[:,2]]-xy[faces[:,0]]
    signed=a[:,0]*b[:,1]-a[:,1]*b[:,0];faces=faces[np.abs(signed)>1e-14];signed=signed[np.abs(signed)>1e-14]
    faces[signed<0]=faces[signed<0][:,[0,2,1]]
    return xy,faces


def make_layers(model,params,progress=lambda value:None):
    matrix=frame(params.build_normal);model=surface(model,'Model');local=model.copy(deep=True);local.points=np.asarray(model.points)@matrix
    oriented=local.compute_normals(point_normals=False,cell_normals=True,consistent_normals=True,auto_orient_normals=True)
    normals=np.asarray(oriented.cell_data['Normals'])[:,2]
    top=oriented.extract_cells(normals>1e-8).extract_surface(algorithm=None).triangulate()
    bottom=oriented.extract_cells(normals<-1e-8).extract_surface(algorithm=None).triangulate()
    source_faces=dict(bottom=bottom.n_cells,top=top.n_cells)
    print('[Direct interpolation] Own surface faces: '+json.dumps(source_faces),flush=True)
    if params.needRemesh and params.adaptive_tessellation:
        bottom,bottom_audit=coarsen(bottom,params.remeshDeviation*.99)
        top,top_audit=coarsen(top,params.remeshDeviation*.99)
    else:bottom_audit=top_audit=dict(applied=False)
    lower=HeightGuide(bottom,'Bottom',params.remeshDeviation);upper=HeightGuide(top,'Top',params.remeshDeviation)
    xy,faces=common_mesh(lower,upper)
    lo=lower.evaluate(xy)
    hi=upper.evaluate(xy);gap=hi-lo
    if np.any(gap<=1e-7):raise ValueError('The top must be above the bottom throughout their common footprint.')
    maximum=float(gap.max());first=params.first_layer_mm/maximum;step=params.sliceThickness/maximum
    levels=np.arange(first,1.-1e-10,step)
    if not len(levels):raise ValueError('First offset is above the guide interval.')
    if len(levels)>params.max_layers:raise ValueError('Requested layers exceed Maximum layers.')
    result=pv.MultiBlock();audit=dict(method='direct_surface_interpolation',formula='(1-t)*bottom(u,v)+t*top(u,v)',
        guide_source='Model top and bottom',source_faces=source_faces,bottom_tessellation=bottom_audit,top_tessellation=top_audit,
        common_vertices=len(xy),common_faces=len(faces),maximum_vertical_gap_mm=params.sliceThickness,tetgen_used=False,
        bottom_plane_deviation_mm=lower.plane_deviation if lower.plane is not None else None)
    print('[Direct guide interpolation] '+json.dumps(dict(common_vertices=len(xy),common_faces=len(faces),layers=len(levels),tetgen_used=False)),flush=True)
    for index,t in enumerate(levels):
        progress(int(100*index/len(levels)))
        vertices=np.column_stack((xy,lo+t*gap));layer=pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces)).ravel())
        if params.needRemesh:
            if params.adaptive_tessellation:
                # The common triangulation is already adaptively remeshed.
                # Reuse it across the family instead of decimating every layer.
                detail=dict(shared_guide_tessellation=True,bottom=bottom_audit,top=top_audit)
                layer.field_data['remesh_method']=['adaptive_feature_preserving'];layer.field_data['remesh_audit']=[json.dumps(detail)]
            else:
                from utils.slicingRemesh import remesh_surface
                layer=remesh_surface(layer,targetlen=params.targetEdgeLength,maximum_deviation_mm=params.remeshDeviation,iterations=params.remeshIterations)
        layer.points=np.asarray(layer.points)@matrix.T
        f=triangles(layer);p=np.asarray(layer.points)[f];normal=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);length=np.linalg.norm(normal,axis=1)
        if np.any(length<=0):raise ValueError('Interpolation produced degenerate triangles.')
        layer.cell_data['field_gradient']=normal/length[:,None]
        layer.set_active_scalars(None)
        layer.field_data['layer_scalar']=[float(t)];layer.field_data['slicing_method']=['direct_guide_interpolation']
        layer.field_data['layer_height_mm']=[params.sliceThickness]
        if params.build_normal=='Z':layer.field_data['generator_axes']=[3]
        result[f'{index}_C{index}_M_0']=layer
    if not len(result):raise ValueError('No interpolated layers intersect the model.')
    result.field_data['slicing_method']=['direct_guide_interpolation'];result.field_data['direct_guide_report']=[json.dumps(audit)]
    result.field_data['layer_height_mm']=[params.sliceThickness]
    if params.build_normal=='Z':result.field_data['generator_axes']=[3]
    progress(100)
    return result
