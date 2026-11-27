"""Geometry-only screening before an FEA solve; independent of trained fields."""
import json
import numpy as np


def quality_report(mesh, minimum_angle=1.):
    p=np.asarray(mesh.points,dtype=float)[mesh.cells.reshape(-1,5)[:,1:]]
    indices=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
    face=p[:,indices];normals=np.cross(face[:,:,1]-face[:,:,0],face[:,:,2]-face[:,:,0])
    inward=np.einsum('nij,nij->ni',normals,p-face[:,:,0])>0
    normals=np.where(inward[:,:,None],-normals,normals)
    lengths=np.linalg.norm(normals,axis=2)
    normals/=np.maximum(lengths[:,:,None],1e-300)
    angles=[]
    for i in range(4):
        for j in range(i):angles.append(np.degrees(np.arccos(np.clip(-np.einsum('ni,ni->n',normals[:,i],normals[:,j]),-1,1))))
    smallest=np.min(np.asarray(angles),axis=0)
    matrix=p[:,1:]-p[:,:1];det=np.linalg.det(matrix)
    edge=np.max(np.linalg.norm(p[:,:,None,:]-p[:,None,:,:],axis=3),axis=(1,2))
    degenerate=(~np.isfinite(p).all(axis=(1,2)))|(~np.isfinite(det))|(abs(det)<=np.maximum(edge**3,1e-300)*np.finfo(float).eps*8)
    smallest=np.where(degenerate,0.,smallest)
    return dict(tetrahedra=len(p),minimum_dihedral_degrees=float(smallest.min()) if len(p) else None,
        severe_angle_threshold_degrees=float(minimum_angle),severely_thin_tetrahedra=int((smallest<minimum_angle).sum()),degenerate_tetrahedra=int(degenerate.sum()))


def record_quality(mesh, report):
    mesh.field_data['tetgen_quality_report_json']=[json.dumps(report,separators=(',',':'))]
    return mesh
