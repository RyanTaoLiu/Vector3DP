"""Small rigid pose refinement; heights and area weights are frozen per pass.

This estimates a pose, not head clearance. Model/support fields must be rebuilt
and checked after placement. It does not modify a learned scalar function.
"""
import numpy as np


def refine_height_weighted_angles(directions, centers, areas, model_height,
                                  falloff_percent=20., maximum_angle_degrees=10.):
    from scipy.optimize import minimize
    directions=np.asarray(directions,dtype=float)
    centers=np.asarray(centers,dtype=float)
    areas=np.asarray(areas,dtype=float)
    if (directions.ndim!=2 or directions.shape[1:]!=(3,) or centers.shape!=directions.shape
            or areas.shape!=(len(directions),) or not np.isfinite(directions).all()
            or not np.isfinite(centers).all() or not np.isfinite(areas).all()):
        raise ValueError('Height-weighted orientation needs finite face directions, centers and areas.')
    if (not np.isfinite([model_height,falloff_percent,maximum_angle_degrees]).all()
            or model_height<=0 or not 0<falloff_percent<=1000 or not 0<=maximum_angle_degrees<=45):
        raise ValueError('Require positive height/falloff and a refinement angle between 0 and 45 degrees.')
    lengths=np.linalg.norm(directions,axis=1)
    keep=(lengths>1e-12)&(areas>0)
    if not keep.any():raise ValueError('No nonzero, positive-area directions for height-weighted refinement.')
    unit=directions[keep]/lengths[keep,None]
    heights=centers[keep,2]
    length=float(model_height)*float(falloff_percent)/100.
    # Subtracting the minimum height cancels the same factor in numerator and
    # denominator; uniform platform lift therefore cannot change the weights.
    log_weights=np.log(areas[keep])-(heights-heights.min())/length
    weights=np.exp(log_weights-log_weights.max())
    weights/=weights.sum()
    limit=float(np.deg2rad(maximum_angle_degrees))

    def angles(candidate):
        x,y=np.asarray(candidate,dtype=float)*limit
        radius=float(np.hypot(x,y))
        sine_over_radius=float(np.sinc(radius/np.pi))
        dot=np.cos(radius)*unit[:,2]+sine_over_radius*(x*unit[:,1]-y*unit[:,0])
        return np.arccos(np.clip(dot,-1.,1.))

    def objective(candidate):
        theta=angles(candidate)
        return float(np.dot(weights,theta*theta))

    initial=objective(np.zeros(2));chosen=np.zeros(2);status='no_improvement'
    success=True;iterations=0
    if limit>0 and initial>1e-16:
        result=minimize(objective,np.zeros(2),method='SLSQP',bounds=[(-1.,1.),(-1.,1.)],
            constraints=[dict(type='ineq',fun=lambda x:1.-float(np.dot(x,x)))],
            options=dict(maxiter=80,ftol=1e-12,eps=1e-7))
        success=bool(result.success);iterations=int(result.nit)
        if success and np.isfinite(result.x).all():
            candidate=np.asarray(result.x,dtype=float)
            magnitude=float(np.linalg.norm(candidate))
            if magnitude>1.:candidate=candidate/magnitude
            if objective(candidate)<initial-1e-14:
                chosen=candidate;status='refined'
        elif not success:status='kept_initial_optimizer_not_converged'
    elif limit==0:status='zero_adjustment_limit'
    vector=np.array([chosen[0]*limit,chosen[1]*limit,0.])
    angle=float(np.linalg.norm(vector));rotation=np.eye(3)
    if angle>1e-14:
        x,y,z=vector/angle
        cross=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        rotation=np.eye(3)+np.sin(angle)*cross+(1.-np.cos(angle))*(cross@cross)
    report=dict(enabled=True,status=status,optimizer_success=success,iterations=iterations,
        adjustment_angle_degrees=float(np.degrees(angle)),maximum_angle_degrees=float(maximum_angle_degrees),
        falloff_percent=float(falloff_percent),falloff_length_model_units=length,
        weighted_angle_squared_before_degrees2=initial*(180./np.pi)**2,
        weighted_angle_squared_after_degrees2=objective(chosen)*(180./np.pi)**2,
        boundary_faces_used=int(keep.sum()),
        weighting='triangle area * exp(-height / decay length); normalized; frozen after initial pose',
        scope='Rigid pose estimate only; regenerate downstream data and check collisions.')
    return rotation,report
