import pytest

import synapse3d as s3d


@pytest.fixture
def scene():
    s = s3d.Scene(resolution=(320, 180), fps=10)
    s.add_studio_lighting()
    return s


@pytest.fixture
def floor(scene):
    return s3d.Plane(10, name="floor").add_to(scene)
