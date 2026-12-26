"""Optional rigid-body simulation with MuJoCo, baked to keyframes so the timeline stays scrubbable."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel

from ..core import math3d as m3
from ..core.errors import InvalidParameterError, SynapseError
from ..core.math3d import VecLike
from ..core.node import SceneNode

if TYPE_CHECKING:
    from ..core.scene import Scene


class SimulationResult(BaseModel):
    """Outcome of a simulation."""

    start: float
    end: float
    settled: bool
    warnings: list[str]


class PhysicsError(SynapseError):
    """The simulation is unavailable or became unstable."""

    code = "PHYSICS"


def simulate(scene: Scene, duration: float, objects: Sequence[SceneNode] | None,
             velocities: dict[str, VecLike] | None, friction: float) -> SimulationResult:
    """Simulate top-level objects from the end of the timeline and schedule the result.

    Objects marked fixed, and objects not listed in ``objects``, act as immovable obstacles. Every mesh
    collides as its convex hull, so nothing can fall *into* a mug.
    """
    try:
        import mujoco
    except ImportError as exc:
        raise PhysicsError("Physics needs the optional package 'mujoco'.",
                           suggestion="Run: pip install 'synapse3d[physics]'") from exc
    from ..animation.actions import NodeAction, Parallel

    duration = m3.number(duration, "duration", above=0)
    friction = m3.number(friction, "friction", minimum=0)
    movers = [o for o in (scene.objects if objects is None else objects) if not o.fixed]
    if any(o not in scene.objects for o in movers):
        raise InvalidParameterError("Only top-level scene objects can be simulated.", suggestion="Pass items of scene.objects.")
    unknown = set(velocities or {}) - {o.name for o in movers}
    if unknown:
        raise InvalidParameterError(f"velocities names unknown objects: {sorted(unknown)}.",
                                    suggestion=f"Use names from {[o.name for o in movers]}.")
    if not movers:
        raise InvalidParameterError("There is nothing to simulate.", suggestion="Add an object that is not fixed.")
    start, before = scene.timeline.cursor, scene.time
    warnings: list[str] = []
    spec = mujoco.MjSpec()
    spec.option.gravity = [0, -9.81, 0]
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    scene.evaluate(start)
    try:
        for i, obj in enumerate(scene.objects):
            moving = obj in movers
            p, q, _ = m3.decompose(obj.world_matrix)
            body = spec.worldbody.add_body(name=f"b{i}", pos=p, quat=[q[3], *q[:3]]) if moving else spec.worldbody
            if moving:
                body.add_freejoint()
            to_body = np.linalg.inv(m3.compose(p, q, np.ones(3))) if moving else np.eye(4)
            for j, mesh in enumerate(obj.meshes()):
                if not mesh.geometry.convex:
                    warnings.append(f"'{mesh.name}' in '{obj.name}' is concave and collides as its convex hull.")
                pts = m3.transform_points(to_body @ mesh.world_matrix, mesh.geometry.solid_hull_vertices)
                if mesh.kind == "plane":  # a thick slab cannot be tunnelled through
                    pts = np.vstack([pts, pts - (0, 0.5, 0)])
                spec.add_mesh(name=f"m{i}_{j}", uservert=pts.ravel().tolist())
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}_{j}", friction=[friction, 0.005, 0.0001],
                              density=500, solref=[0.005, 1], solimp=[0.98, 0.995, 0.0005, 0.5, 2], condim=4)
        try:
            model = spec.compile()
        except Exception as exc:
            raise PhysicsError(f"The scene could not be prepared for physics: {exc}",
                               suggestion="Remove extremely small or flat meshes.") from exc
        data = mujoco.MjData(model)
        address = {id(o): model.body(f"b{i}").jntadr[0] for i, o in enumerate(scene.objects) if o in movers}
        for o in movers:
            v = (velocities or {}).get(o.name)
            if v is not None:
                dof = model.jnt_dofadr[address[id(o)]]
                data.qvel[dof:dof + 3] = m3.vec(v, 3, "velocity")
        count = max(2, int(np.ceil(duration * scene.fps)) + 1)
        times = np.linspace(0, duration, count)
        poses: dict[int, list[Any]] = {id(o): [] for o in movers}
        for t in times:
            while data.time < t - 1e-9:
                mujoco.mj_step(model, data)
            for o in movers:
                k = model.jnt_qposadr[address[id(o)]]
                poses[id(o)].append(data.qpos[k:k + 7].copy())
        if not np.all(np.isfinite(data.qpos)) or np.abs(data.qpos).max() > 1e5:
            raise PhysicsError("The simulation became unstable.",
                               suggestion="Resolve overlaps first with scene.resolve_collisions().")
        settled = bool(np.abs(data.qvel).max() < 0.02)
        tracks = {k: np.array(v) for k, v in poses.items()}
    finally:
        scene.evaluate(before)

    def action(node: SceneNode) -> NodeAction:
        track = tracks[id(node)]
        pos, quat = track[:, :3], track[:, [4, 5, 6, 3]]

        def locate(tau: float) -> tuple[int, float]:
            x = min(tau / duration, 1.0) * (count - 1)
            i = min(int(x), count - 2)
            return i, x - i

        def position(tau: float) -> Any:
            i, u = locate(tau)
            return pos[i] + (pos[i + 1] - pos[i]) * u

        def rotation(tau: float) -> Any:
            i, u = locate(tau)
            return m3.quat_slerp(quat[i], quat[i + 1], u)
        return NodeAction(node, duration, "simulate", lambda: {"position": position, "rotation": rotation})

    span = scene.timeline.schedule(Parallel([action(o) for o in movers]), start)
    return SimulationResult(start=span.start, end=span.end, settled=settled, warnings=warnings)
