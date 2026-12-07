"""Final-graph-only conditional finite-surface/actual-beam confirmation.

Never import this from pair workers. Original angular rejection is only a
candidate. Unknown surface/edge/hole evidence is counted, never certified as
visible or accurate. XYZ does not establish opacity or semantic permanence.
"""
from collections import Counter
import copy
import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree, Delaunay, QhullError

EVIDENCE_MODE='finite_raw_source_surface_actual_target_beams_v1'
CALIBRATION={
    'schema':'independent_station_surface_noise_calibration_v1',
    'calibration_sha256':'85e824641104e3059629e8000e53bf1522ea50855d10c2beebbaa1d8ebab2aa0',
    'controls_sha256':'0428f476cf46b0236e1e8c18600289b0ec9489f2d3a1492249cf849de7324ed7',
    'split':'even center ordinals per station fit noise; odd ordinals held out from fitting',
    'calibration_centers':40,'calibration_frames':196,
    'maximum_plane_p95_residual_m':0.02268639367804812,
    'geometry_to_raw_plane_offset_m':0.010363141382287507,
    'maximum_normal_to_second_variance':.02,'minimum_second_to_first_variance':.15,
    'minimum_points':12,'patch_radius_m':.3,'maximum_triangle_edge_m':.15,
    'source_votes':3,'target_votes':3,'radial_margin_m':.3,
    'sensor_accuracy_or_opacity_certified':False,
}


def _require(condition,message):
    if not condition:raise ValueError(message)


class _LocalPatch:
    def __init__(self,points):
        self.reason=None;self.self_hole_triangles=0;self.details={}
        points=np.asarray(points,dtype=float)
        _require(points.ndim==2 and points.shape[1]==3 and np.isfinite(points).all(),'invalid local raw surface')
        points=np.unique(points,axis=0)
        self.details['raw_points']=len(points)
        if len(points)<CALIBRATION['minimum_points']:self.reason='insufficient_distinct_source_samples';return
        self.center=points.mean(axis=0);delta=points-self.center
        values,vectors=np.linalg.eigh(delta.T@delta/len(points))
        if values[2]<=0 or values[1]<CALIBRATION['minimum_second_to_first_variance']*values[2]:
            self.reason='line_or_narrow_source_footprint';return
        normal_ratio=float(values[0]/values[1]);self.details['normal_to_second_variance']=normal_ratio
        if normal_ratio>CALIBRATION['maximum_normal_to_second_variance']:
            self.reason='mixed_or_curved_source_structure';return
        self.normal=vectors[:,0];self.basis=vectors[:,1:]
        residual=np.abs(delta@self.normal);p95=float(np.quantile(residual,.95))
        self.details.update(residual_p95_m=p95,residual_max_m=float(residual.max()))
        if p95>CALIBRATION['maximum_plane_p95_residual_m']:
            self.reason='source_residual_above_independent_noise_envelope';return
        keep=residual<=CALIBRATION['maximum_plane_p95_residual_m']
        self.details['outlier_vertices_not_used_for_patch']=int((~keep).sum())
        if keep.sum()<CALIBRATION['minimum_points']:self.reason='insufficient_inlier_surface_samples';return
        # Excluded vertices remain in original raw-ray evidence; they are not
        # deleted from any station or used to manufacture an opaque filled face.
        self.xy=(points[keep]-self.center)@self.basis
        self.uncertainty=p95+CALIBRATION['geometry_to_raw_plane_offset_m']
        self.details['normal_uncertainty_m']=self.uncertainty
        try:self.mesh=Delaunay(self.xy)
        except QhullError:self.reason='degenerate_surface_triangulation';return
        vertices=self.xy[self.mesh.simplices]
        edges=np.stack([np.linalg.norm(vertices[:,i]-vertices[:,(i+1)%3],axis=1) for i in range(3)],axis=1)
        self.valid=np.max(edges,axis=1)<=CALIBRATION['maximum_triangle_edge_m']
        twice_area=np.abs(np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0]))
        self.altitudes=np.stack([twice_area/np.maximum(np.linalg.norm(vertices[:,(i+1)%3]-vertices[:,(i+2)%3],axis=1),1e-15) for i in range(3)],axis=1)
        self._boundary_segments=None
        if not self.valid.any():self.reason='no_short_edge_source_faces'

    def _footprint(self,xy):
        triangles=self.mesh.find_simplex(xy);inside=triangles>=0
        valid=inside.copy();valid[inside]&=self.valid[triangles[inside]]
        ids=np.flatnonzero(valid)
        if len(ids):
            # A boundary vertex can belong to a different, interior triangle.
            # Check distance to the UNION boundary, not only this simplex's edges.
            if self._boundary_segments is None:
                # The same lexicographically sorted, undirected union-boundary
                # edges as the former face/edge loops. Interior invalid faces
                # participate exactly as before, including after hole exclusion.
                faces=np.flatnonzero(self.valid)
                neighbors=self.mesh.neighbors[faces]
                boundary=(neighbors<0)|~self.valid[np.maximum(neighbors,0)]
                rows,opposite=np.nonzero(boundary)
                vertices=self.mesh.simplices[faces[rows]]
                edges=np.column_stack((vertices[np.arange(len(rows)),(opposite+1)%3],
                                       vertices[np.arange(len(rows)),(opposite+2)%3]))
                edges=np.unique(np.sort(edges,axis=1),axis=0)
                self._boundary_segments=self.xy[edges]
                self._boundary_vectors=self._boundary_segments[:,1]-self._boundary_segments[:,0]
                self._boundary_squared_lengths=np.sum(self._boundary_vectors*self._boundary_vectors,axis=1)
                self._boundary_tree=cKDTree(self._boundary_segments.mean(axis=1))
                self._boundary_search=float(np.max(np.linalg.norm(self._boundary_vectors,axis=1))/2)+self.uncertainty
            near=self._boundary_tree.query_ball_point(xy[ids],np.nextafter(self._boundary_search,np.inf),workers=1)
            counts=np.fromiter((len(edges) for edges in near),dtype=np.intp,count=len(ids))
            if counts.any():
                # Flatten only returned ray/edge incidences, preserving every
                # exact projection operation and the inclusive <= erosion test.
                # Bounded arithmetic batches avoid a ray-by-all-edges matrix.
                rows=np.repeat(ids,counts)
                edge_ids=np.concatenate(near).astype(np.intp,copy=False)
                for start in range(0,len(rows),65536):
                    selected=rows[start:start+65536];edges=edge_ids[start:start+65536]
                    segments=self._boundary_segments[edges];vectors=self._boundary_vectors[edges]
                    along=np.clip(np.sum((xy[selected]-segments[:,0])*vectors,axis=1)/self._boundary_squared_lengths[edges],0.,1.)
                    distance=np.linalg.norm(xy[selected]-(segments[:,0]+along[:,None]*vectors),axis=1)
                    valid[selected[distance<=self.uncertainty]]=False
        return triangles,valid

    def contains(self,q):
        if self.reason:return False
        if abs((q-self.center)@self.normal)>self.uncertainty:return False
        return bool(self._footprint(((q-self.center)@self.basis)[None,:])[1][0])

    def rays(self,returns,origin):
        points=np.asarray(returns,dtype=float);origin=np.asarray(origin,dtype=float)
        _require(points.ndim==2 and points.shape[1]==3 and origin.shape==(3,) and
                 np.isfinite(points).all() and np.isfinite(origin).all(),'invalid actual ray inputs')
        n=len(points);out={'triangles':np.full(n,-1,dtype=int),'intersections':np.zeros(n,dtype=bool),
            'contradictions':np.zeros(n,dtype=bool),'matches':np.zeros(n,dtype=bool)}
        if self.reason or not n:return out
        vectors=points-origin;ranges=np.linalg.norm(vectors,axis=1)
        directions=np.divide(vectors,ranges[:,None],out=np.zeros_like(vectors),where=ranges[:,None]>1e-6)
        incidence=directions@self.normal;eligible=(ranges>1e-6)&(np.abs(incidence)>1e-5)
        ids=np.flatnonzero(eligible);distance=((self.center-origin)@self.normal)/incidence[eligible]
        forward=distance>0;ids=ids[forward];distance=distance[forward]
        locations=origin+directions[ids]*distance[:,None]
        triangles,inside=self._footprint((locations-self.center)@self.basis)
        ids=ids[inside];distance=distance[inside];triangles=triangles[inside]
        margin=CALIBRATION['radial_margin_m']+self.uncertainty/np.abs(incidence[ids])
        out['triangles'][ids]=triangles;out['intersections'][ids]=True
        out['contradictions'][ids]=ranges[ids]-distance>margin
        out['matches'][ids]=np.abs(ranges[ids]-distance)<=margin
        return out

    def exclude_observed_holes(self,observations):
        if self.reason:return
        invalid=set()
        for origin,points in observations:
            result=self.rays(points,origin)
            invalid.update(result['triangles'][result['contradictions']].tolist())
        if invalid:
            self.valid[list(invalid)]=False
            self._boundary_segments=None
        self.self_hole_triangles=len(invalid)
        if not self.valid.any():self.reason='faces_disproved_by_source_raw_rays'


def _cone(ray,center,radius):
    if ray.tree is None:return np.empty((0,3))
    distance=np.linalg.norm(center)
    if distance<=radius:return ray.points
    chord=2*np.sin(np.arcsin(min(1.,radius/distance))/2)
    return ray.points[ray.tree.query_ball_point(center/distance,np.nextafter(chord,np.inf),workers=1)]


def _source_trees(evidence):
    trees=getattr(evidence,'_final_surface_xyz_trees',None)
    if trees is None:
        trees=[cKDTree(raw) for raw in evidence.raw_frames]
        evidence._final_surface_xyz_trees=trees
    return trees


def audit_query(source_center,q,transform,source,target):
    radius=CALIBRATION['patch_radius_m'];source_radius=radius+CALIBRATION['maximum_plane_p95_residual_m']+1e-6
    target_radius=source_radius*float(np.linalg.norm(transform[:3,:3],ord=2))+1e-6
    own=[_cone(ray,source_center,source_radius) for ray in source._rays]
    own=[(transform[:3,3],p@transform[:3,:3].T+transform[:3,3]) for p in own]
    other=[_cone(ray,q,target_radius) for ray in target._rays]
    crossings=np.zeros((5,5),dtype=int);intersections=np.zeros((5,5),dtype=int);matches=np.zeros((5,5),dtype=int)
    frames=[]
    for i,(raw,tree) in enumerate(zip(source.raw_frames,_source_trees(source),strict=True)):
        points=raw[tree.query_ball_point(source_center,radius,workers=1)]
        patch=_LocalPatch(points@transform[:3,:3].T+transform[:3,3])
        reason=patch.reason
        if reason is None and not patch.contains(q):reason='query_outside_uncertainty_eroded_source_footprint'
        if reason is None:
            patch.exclude_observed_holes(own)
            reason=patch.reason
            if reason is None and not patch.contains(q):reason='query_face_or_boundary_disproved_by_source_raw_rays'
        if reason is None:
            for j,returns in enumerate(other):
                result=patch.rays(returns,np.zeros(3))
                crossings[i,j]=int(result['contradictions'].sum());intersections[i,j]=int(result['intersections'].sum());matches[i,j]=int(result['matches'].sum())
        frames.append({'status':reason or 'eligible','source_observed_hole_faces':patch.self_hole_triangles,**patch.details})
    qualified=sum(frame['status']=='eligible' for frame in frames)
    source_votes=int(np.sum(np.sum(crossings>0,axis=1)>=CALIBRATION['target_votes']))
    confirmed=qualified>=CALIBRATION['source_votes'] and source_votes>=CALIBRATION['source_votes']
    if qualified<CALIBRATION['source_votes']:category='unknown_source_surface_or_boundary'
    elif confirmed:category='conditional_actual_beam_crossing'
    elif not intersections.any():category='unknown_no_actual_ray_inside_finite_patch'
    elif not crossings.any():category='not_contradicted_by_actual_rays'
    else:category='unknown_insufficient_distinct_source_target_votes'
    return {'category':category,'confirmed':bool(confirmed),'source_eligible_frames':qualified,
        'source_frames_with_three_target_votes':source_votes,'source_frames':frames,
        'actual_ray_crossings':crossings.tolist(),'actual_ray_intersections':intersections.tolist(),'actual_ray_matches':matches.tolist()}


def final_direction_check(target_evidence,source_evidence,transform,*,angular_report=None,
                          maximum_fraction=.05,minimum_support=200,minimum_contradictions=20):
    """Keep original supported denominator/options; only confirm rejected points."""
    from visibility_evidence import TemporalRayEvidence,_frame_masks
    from ray_consistency import _finite_points,_sample
    _require(type(target_evidence) is TemporalRayEvidence and type(source_evidence) is TemporalRayEvidence,
             'finite-surface final mode requires verified temporal raw evidence on both sides')
    _require(len(target_evidence.raw_frames)==len(source_evidence.raw_frames)==5 and
             target_evidence.required_votes==source_evidence.required_votes==3,'final mode requires original five-frame/three-vote evidence')
    options=dict(maximum_fraction=maximum_fraction,minimum_support=minimum_support,minimum_contradictions=minimum_contradictions)
    # Even a caller-supplied candidate report cannot bypass original option/SE3 validation.
    target_evidence.check(np.empty((0,3)),transform,**options)
    if angular_report is None:angular_report=target_evidence.check(source_evidence.points,transform,**options)
    original=copy.deepcopy(angular_report)
    _require(all(original.get(k)==v for k,v in options.items()),'angular candidate options differ')
    report=copy.deepcopy(original)
    detail={'schema':'final_surface_confirmation_v1','evidence_mode':EVIDENCE_MODE,'applied':False,
        'original_angular_rejected':bool(original['rejected']),'original_supported':original['supported'],
        'original_contradictions':original['contradictions'],'confirmed_contradictions':0,'unconfirmed_conflicts_unknown':0,
        'support_denominator_unchanged':True,'point_counting_unit':'original sampled source point, not target ray count',
        'source_required_votes':3,'target_required_votes':3,'calibration':copy.deepcopy(CALIBRATION),
        'geometric_accuracy_certified':False,'semantic_staticness_certified':False,'unknown_is_validation_pass':False}
    report.update(evidence_mode=EVIDENCE_MODE,surface_confirmation=detail)
    if not original['rejected']:
        detail['reason']='original_angular_direction_not_rejected';return report
    transform=np.asarray(transform,dtype=float)
    sample=_sample(_finite_points(source_evidence.points),target_evidence.maximum_source_points)
    q=sample@transform[:3,:3].T+transform[:3,3]
    valid=np.isfinite(q).all(axis=1)&(np.linalg.norm(q,axis=1)>1e-6);sample,q=sample[valid],q[valid]
    masks=[target_evidence.frame_masks(ray,q) for ray in target_evidence._rays]
    supported=np.sum([x[0] for x in masks],axis=0)>=3
    candidates=supported&(np.sum([x[1] for x in masks],axis=0)>=3)
    _require(int(supported.sum())==original['supported'] and int(candidates.sum())==original['contradictions'] and
             len(q)==original['points'],'angular candidate sampling/masks differ')
    confirmed=np.zeros(len(q),dtype=bool);reasons=Counter();frame_reasons=Counter();examples=[];digest=hashlib.sha256()
    for index in np.flatnonzero(candidates):
        point=audit_query(sample[index],q[index],transform,source_evidence,target_evidence)
        confirmed[index]=point['confirmed'];reasons[point['category']]+=1
        frame_reasons.update(frame['status'] for frame in point['source_frames'])
        record={'source_sample_id':int(index),**point}
        digest.update((json.dumps(record,sort_keys=True,allow_nan=False)+'\n').encode())
        if len(examples)<32:examples.append(record)
    count=int(confirmed.sum());unknown=int(candidates.sum())-count
    fraction=count/original['supported'] if original['supported'] else None
    rejected=original['supported']>=minimum_support and count>=minimum_contradictions and fraction>maximum_fraction
    excess=[entry[2][(entry[2]>0)&confirmed] for entry in masks];excess=np.concatenate(excess)
    report.update(contradictions=count,fraction=fraction,all_point_fraction=count/len(q) if len(q) else 0.,
        excess_p95_m=float(np.quantile(excess,.95)) if len(excess) else None,rejected=bool(rejected),
        status='contradicted' if rejected else 'unknown')
    if not rejected:report['unknown_reason']='angular_conflicts_not_confirmed_by_finite_raw_surfaces'
    detail.update(applied=True,confirmed_contradictions=count,unconfirmed_conflicts_unknown=unknown,
        categories=dict(reasons),source_frame_reasons=dict(frame_reasons),all_candidate_points_examined=True,
        candidate_point_count=int(candidates.sum()),point_evidence_sha256=digest.hexdigest(),point_examples=examples,
        point_example_limit=32,original_angular_excess_p95_m=original['excess_p95_m'],
        original_angular_fraction=original['fraction'],
        limitations='Conditional local continuity/opacity evidence only; station-to-station scene change is not distinguished from pose error.')
    return report
