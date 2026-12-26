"""Synapse3D: declarative 3D modeling, layout, animation and headless rendering.

>>> import synapse3d as s3d
>>> scene = s3d.Scene().add_studio_lighting()
>>> floor = s3d.Plane(6).add_to(scene)
>>> ball = s3d.Sphere(0.3, name="ball").place_on(floor).add_to(scene)
>>> scene.inspect().ok
True
"""

from . import characters, effects
from .animation.actions import Action, KeyframeTrack, Parallel, Stagger, Wait
from .animation.actions import Sequence_ as Sequence
from .animation.easing import Ease
from .animation.rigging import Joint, Limb
from .animation.shots import Shot
from .animation.skinning import Rig
from .core.errors import (
    AnimationConflictError,
    ExportError,
    GeometryOperationError,
    IKTargetUnreachableError,
    InvalidParameterError,
    InvalidSocketError,
    PlacementError,
    RenderBackendError,
    SceneGraphError,
    SpatialCollisionError,
    SynapseError,
)
from .core.node import Anchor, Bounds, Group, OrientedBounds, SceneNode
from .core.scene import Camera, Light, Scene
from .data.flow import arrows, color_bar, height_map, scatter, streamlines
from .data.pointcloud import PointCloud
from .geometry import procedural
from .geometry.builders import Extrude, Loft, ParametricSurface, Revolve, Sweep, circle, rectangle
from .geometry.fields import SDF, Volume
from .geometry.mesh import Geometry, Mesh
from .geometry.primitives import (
    Box,
    Capsule,
    Cone,
    Cylinder,
    Plane,
    Primitive,
    RoundedBox,
    Sphere,
    Text3D,
    Torus,
)
from .inspect.diagnostics import SpatialReport, TimelineReport
from .layout.constraints import distribute
from .materials.pbr import PBRMaterial, Texture
from .materials.pbr import PBRMaterial as Material
from .maths.plots import Axes, Counter, Curve, DashedLine, Formula, bar_chart
from .physics.soft import Cloth, Rope
from .render.grade import Look

__version__ = "0.3.0"

__all__ = [
    "Action", "Anchor", "AnimationConflictError", "Axes", "Bounds", "Box", "Camera", "Capsule", "Cloth", "Cone",
    "Counter", "Curve", "Cylinder", "DashedLine", "Ease", "ExportError", "Extrude", "Formula", "Geometry",
    "GeometryOperationError", "Group", "IKTargetUnreachableError", "InvalidParameterError", "InvalidSocketError",
    "Joint", "KeyframeTrack", "Light", "Limb", "Loft", "Look", "Material", "Mesh", "OrientedBounds", "PBRMaterial",
    "Parallel", "ParametricSurface", "PlacementError", "Plane", "PointCloud", "Primitive", "RenderBackendError",
    "Revolve", "Rig", "Rope", "RoundedBox", "SDF", "Scene", "SceneGraphError", "SceneNode", "Sequence", "Shot",
    "SpatialCollisionError", "SpatialReport", "Sphere", "Stagger", "Sweep", "SynapseError", "Text3D", "Texture",
    "TimelineReport", "Torus", "Volume", "Wait", "arrows", "bar_chart", "characters", "circle", "color_bar",
    "distribute", "effects", "height_map", "procedural", "rectangle", "scatter", "streamlines",
]
