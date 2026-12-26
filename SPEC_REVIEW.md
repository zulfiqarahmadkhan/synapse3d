# Review of the Synapse3D specification

Reviewed file: `Synapse3D_Architecture_Spec_261226_012154.pdf`. The design is sound and was built as written, except for the points below.

## Problems in the spec that had to be fixed

| # | In the spec | Problem | What was built |
| --- | --- | --- | --- |
| 1 | "-Z = Forward, matching glTF 2.0" (4.2); "+Z/-Z forward" (4.3) | glTF defines the front of an asset as +Z. Only cameras look along -Z. The text contradicts itself, so `facing()` had no defined result. | Objects face +Z, cameras and lights -Z. |
| 2 | `mug.animate.move_to(table.top_center)` (6) | Shapes are centred on their origin, so this would sink the mug halfway into the table. | `top_center` remembers that it is a top. The matching face of the moving object is lined up, so the mug lands on the table. Plain coordinates still move the origin. |
| 3 | Settling "raycasts down" (4.3) | Rays from corners miss common cases, such as a plank lying across two trestles. | The object is lowered by the true gap between the solids until they touch. |
| 4 | Export through `trimesh` (2) | trimesh cannot write animation, so the animated scene would export frozen. | Own GLB writer with animation, camera and lights. |
| 5 | Only bounding-box or mesh collisions (2, 5.1) | Bounding boxes report a pen inside a mug as a collision. | Tests on the exact solids. Overlap is exact for convex shapes; concave shapes get a separating distance that may be slightly longer than the minimum. |
| 6 | `inspect(time=0.0)` only (5.1) | A scene can be fine at the start and collide halfway through. | `scene.inspect_timeline()` checks the whole animation. |
| 7 | "physics" in the title and stack, but in no phase (7) | It was never scheduled, and stepping a simulation breaks exact time scrubbing. | Optional `scene.simulate()` on MuJoCo, baked to keyframes. |
| 8 | `pybullet` or `mujoco` (2) | Two engines double the work, and MuJoCo is the more actively developed one. | MuJoCo only. |
| 9 | Two actions on one object at the same time | Undefined: the last one would silently win. | `AnimationConflictError` with the first free start time. |

## Additions

- Warnings for objects that would tip over, and for actions that were created but never scheduled.
- `camera.frame(...)` to fit objects in the picture, and a built-in studio environment (metal looks black without one).
- `strict=True` on video export, which refuses to render a scene with layout errors.
- WebM and GIF output, and file import with `Mesh.load`.
- Automated tests that run every code sample in the documentation.

Version 0.2 goes beyond the spec: mesh tools, blended shapes and volumes, bones, cloth and rope, characters, effects, camera shots,
graphs and formulas, point clouds, and a realistic renderer. See [LLM_GUIDE.md](LLM_GUIDE.md).

Version 0.3 adds a cinematic finish to the realistic renderer: a computed daylight sky with clouds, height fog with light beams,
skin, wax, varnish and velvet, surfaces with relief and puddles, fur, grass, trees and rocks, motion blur and film looks.

## Acceptance criteria

| Criterion | Status |
| --- | --- |
| No uncaught native errors | Met for about 50 kinds of invalid input covered by tests |
| Bit-identical time scrubbing | Met, tested in random order over all action types |
| Docstrings, type annotations, `LLM_GUIDE.md` | Met, enforced by a test and strict mypy |
| Headless operation | Met on Windows 11, on an NVIDIA GPU and on the CPU software renderer |
| **Headless Linux** | **Not verified.** No Linux machine was available. `.github/workflows/ci.yml` runs the full suite on Ubuntu with lavapipe, but it has not been run yet. |

## Suggested next steps

1. Run the CI workflow once to close the Linux criterion.
2. Write bones and changing shapes to glTF. They work in pictures and videos (version 0.2), but are not exported.
3. Convex decomposition for physics, so objects can fall into containers.
4. A sound track option for video export.
