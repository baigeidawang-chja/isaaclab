"""Read-only source geometry and air runtime audits; never edit the USD."""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from isaacsim.core.utils.stage import get_current_stage
from .five_body_asset import MAPPING


def geometry_audit(path):
    stage=Usd.Stage.Open(str(path));xf=UsdGeom.XformCache()
    bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    bodies=[];collisions=[];joints=[]
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            api=UsdPhysics.MassAPI(p);T=xf.GetLocalToWorldTransform(p)
            local=api.GetCenterOfMassAttr().Get()
            world=T.Transform(Gf.Vec3d(*local))
            bodies.append(dict(path=str(p.GetPath()),mass_kg=api.GetMassAttr().Get(),
                origin_m=list(T.ExtractTranslation()),com_local_m=list(local),com_world_m=list(world),
                diagonal_inertia_kg_m2=list(api.GetDiagonalInertiaAttr().Get()),
                principal_axes=str(api.GetPrincipalAxesAttr().Get())))
        if p.HasAPI(UsdPhysics.CollisionAPI):
            b=bbox.ComputeWorldBound(p).ComputeAlignedRange();lo=np.array(b.GetMin());hi=np.array(b.GetMax())
            assert np.all(hi>=lo),f'Empty collision bounds: {p.GetPath()}'
            entry=dict(path=str(p.GetPath()),type=p.GetTypeName(),bbox_min_m=lo.tolist(),bbox_max_m=hi.tolist(),
                bbox_center_m=((lo+hi)/2).tolist(),attributes={a.GetName():str(a.Get()) for a in p.GetAttributes()
                    if a.GetName().startswith(('physics:','physxCollision:','physxConvexHullCollision:'))})
            if p.IsA(UsdGeom.Mesh):
                points=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
                entry.update(vertex_count=len(points),local_vertex_centroid_m=points.mean(axis=0).tolist(),
                    local_vertices_min_m=points.min(axis=0).tolist(),local_vertices_max_m=points.max(axis=0).tolist())
            collisions.append(entry)
        if p.IsA(UsdPhysics.RevoluteJoint):
            api=UsdPhysics.RevoluteJoint(p)
            joints.append(dict(path=str(p.GetPath()),axis=api.GetAxisAttr().Get(),
                local_pos0=list(api.GetLocalPos0Attr().Get()),local_pos1=list(api.GetLocalPos1Attr().Get()),
                local_rot0=str(api.GetLocalRot0Attr().Get()),local_rot1=str(api.GetLocalRot1Attr().Get())))
    mass=sum(b['mass_kg'] for b in bodies)
    center=sum(b['mass_kg']*np.array(b['com_world_m']) for b in bodies)/mass
    return dict(bodies=bodies,collisions=collisions,joints=joints,mass_kg=mass,system_com_source_m=center.tolist(),
        note='Authored geometry and COM, not a tire-contact calibration. Bounding-box center is not mass center.')


def air_runtime_audit(robot,recorder,source):
    view=robot.root_physx_view;stage=get_current_stage()
    assert robot.is_fixed_base and robot.num_bodies==5 and robot.num_joints==4
    audit=dict(source=source,fixed_base=True,joint_names=robot.joint_names,body_names=robot.body_names,
        servo_parameters=robot.actuators['wheels'].cfg.parameters,
        servo_physics_dt_s=robot.actuators['wheels'].cfg.physics_dt_s,
        mass_sum_kg=float(view.get_masses().sum()),
        joint_stiffness=view.get_dof_stiffnesses()[0].cpu().tolist(),
        joint_damping=view.get_dof_dampings()[0].cpu().tolist(),wheels={},collisions=[])
    for w,jid in recorder.joints.items():
        bid=recorder.bodies[w];p=stage.GetPrimAtPath('/World/envs/env_0/Cobra/Joints/'+MAPPING[w]['joint'])
        assert not p.HasAPI(UsdPhysics.DriveAPI,'angular')
        assert audit['joint_stiffness'][jid]==audit['joint_damping'][jid]==0
        inertia=float(view.get_inertias()[0,bid].reshape(3,3)[1,1])
        assert np.isclose(inertia,source['wheels'][w]['axle_inertia_kg_m2'],rtol=1e-5)
        audit['wheels'][w]=dict(joint_name=MAPPING[w]['joint'],joint_id=jid,body_name=MAPPING[w]['body'],body_id=bid,
            axis_body=[0,1,0],forward_sign=1,axle_inertia_kg_m2=inertia,armature_kg_m2=float(view.get_dof_armatures()[0,jid]),
            solver_velocity_limit_rad_s=float(view.get_dof_max_velocities()[0,jid]),
            solver_effort_limit_nm=float(view.get_dof_max_forces()[0,jid]),usd_velocity_drive_active=False)
    return audit
