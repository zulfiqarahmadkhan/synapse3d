"""Structured exceptions that a person or an LLM can act on.

Every error carries a stable ``code``, the numbers involved (``details``) and a concrete ``suggestion``.
``err.to_dict()`` returns the same data as plain JSON-compatible values.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class ErrorInfo(BaseModel):
    """Machine-readable form of a :class:`SynapseError`."""

    code: str
    message: str
    suggestion: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return repr(value)


class SynapseError(Exception):
    """Base class of every error Synapse3D raises on purpose."""

    code = "SYNAPSE_ERROR"

    def __init__(self, message: str, *, suggestion: str = "", **details: Any) -> None:
        self.info = ErrorInfo(code=self.code, message=message, suggestion=suggestion, details=_plain(details))
        super().__init__(message)

    @property
    def suggestion(self) -> str:
        """What to change to fix the problem."""
        return self.info.suggestion

    @property
    def details(self) -> dict[str, Any]:
        """The numbers behind the error."""
        return self.info.details

    def to_dict(self) -> dict[str, Any]:
        """Return the error as JSON-compatible data."""
        return self.info.model_dump()

    def __str__(self) -> str:
        text = f"[{self.info.code}] {self.info.message}"
        if self.info.details:
            text += " | " + ", ".join(f"{k}={v}" for k, v in self.info.details.items())
        if self.info.suggestion:
            text += f"\n  Fix: {self.info.suggestion}"
        return text


class InvalidParameterError(SynapseError, ValueError):
    """An argument has the wrong type, shape or range."""

    code = "INVALID_PARAMETER"


class GeometryOperationError(SynapseError):
    """A primitive, builder or boolean could not produce a valid solid."""

    code = "GEOMETRY_OPERATION"


class SceneGraphError(SynapseError):
    """The node hierarchy would become invalid (cycles, duplicate names, missing nodes)."""

    code = "SCENE_GRAPH"


class InvalidSocketError(SynapseError):
    """A named socket does not exist on the target."""

    code = "INVALID_SOCKET"


class PlacementError(SynapseError):
    """A layout request has no solution, e.g. an object placed beside the surface it should rest on."""

    code = "PLACEMENT"


class SpatialCollisionError(SynapseError):
    """Solids overlap and the overlap could not be, or was asked not to be, resolved."""

    code = "SPATIAL_COLLISION"


class AnimationConflictError(SynapseError):
    """Two actions drive the same channel of the same node at the same time."""

    code = "ANIMATION_CONFLICT"


class IKTargetUnreachableError(SynapseError):
    """A limb cannot reach the requested point."""

    code = "IK_UNREACHABLE"


class RenderBackendError(SynapseError):
    """No usable GPU or software adapter, or the video encoder failed."""

    code = "RENDER_BACKEND"


class ExportError(SynapseError):
    """A file could not be exported."""

    code = "EXPORT"
