# Synapse3D

Build 3D scenes in Python by saying where things go relative to each other, check the layout as data, then render video or export glTF. No window, no GUI, no Blender.

![A furry fox and mouse in a misty forest, a person on a rainy neon street, cartoon animals, and 3D graphs](https://raw.githubusercontent.com/zulfiqarahmadkhan/synapse3d/main/docs/gallery.jpg)

Every picture above was made only with this library.

```python
import synapse3d as s3d

scene = s3d.Scene(resolution=(640, 360), fps=30).add_studio_lighting()
floor = s3d.Plane(6).add_to(scene)
table = s3d.procedural.table().place_on(floor).add_to(scene)
mug = s3d.procedural.mug().place_on(table, offset=(-0.4, 0.1)).add_to(scene)

report = scene.inspect()
assert report.ok, report.summary()

scene.camera.look_at(table).frame(table, mug)
scene.play(mug.animate.move_to(table.top_center, duration=1.0, arc=0.2))
scene.render_diagnostic("check.png")
scene.render_video("mug.mp4")
scene.export_gltf("mug.glb")
```

## Install

Python 3.11 or newer and a graphics driver with Vulkan, Metal or DirectX 12.

```bash
pip install synapse3d               # library
pip install "synapse3d[physics]"    # adds MuJoCo for scene.simulate()
```

To work on the library itself:

```bash
git clone https://github.com/zulfiqarahmadkhan/synapse3d
cd synapse3d
pip install -e ".[dev,physics]"
```

On a headless Linux machine without a GPU, install the lavapipe software renderer:

```bash
apt-get install -y mesa-vulkan-drivers libvulkan1
```

Set `SYNAPSE3D_ADAPTER=cpu` to force software rendering, or part of a GPU name (`nvidia`) to pick a device.

## Use it from Claude Code

This repository is also a Claude Code plugin. It teaches Claude the whole library, so you can ask for a scene in plain words.

```text
/plugin marketplace add zulfiqarahmadkhan/synapse3d
/plugin install synapse3d@synapse3d
```

Then ask, for example: *"Make a 5 second video of a fox walking through a misty forest with Synapse3D."*

## What it does

| Area | Features |
| --- | --- |
| Shapes | Box, RoundedBox, Sphere, Cylinder, Cone, Capsule, Torus, Plane, Text3D, Extrude, Revolve, Loft, Sweep, ParametricSurface, file import |
| Modifiers | union, subtract, intersect, bevel, subdivide, mirror, linear and radial arrays |
| Ready-made | table, chair, bookshelf, lamp, room, terrain, gear, stairs, mug |
| Sculpting | twist, bend, taper, displace, smooth, subdivision surfaces, simplify, repair, remesh, blended SDF shapes, isosurfaces |
| Measuring | mass, inertia, curvature, ray hits, sections, contour lines |
| Characters | six small animals, duck, elephant and a person who walk, look, wave, jump, talk and show feelings |
| Effects | cloth, rope, jelly, rain, snow, fire, smoke, sparks, fountain, confetti, waves |
| Maths and data | axes, graphs, surfaces, formulas, counters, bar charts, streamlines, arrows, height maps, point clouds |
| Layout | `place_on`, `place_next_to`, `attach_to`, `facing`, `align_with`, `distribute`, `resolve_collisions` |
| Checks | `scene.inspect()`, `scene.inspect_timeline()`, `scene.render_diagnostic()` |
| Motion | move, spring, path, orbit, rotate, look at, scale, fade, keyframes, two-bone and CCD inverse kinematics, baked physics, morphing, drawing on, bones with smooth skin, camera shots with cuts |
| Rendering | fast renderer, and a realistic one that follows light paths (reflections, glass, soft shadows, depth of field, daylight, fog, skin, puddles, motion blur, film looks) |
| Nature | fur, grass, trees, rocks, sky with clouds |
| Output | PNG, MP4, WebM, GIF, animated GLB, STL, OBJ, PLY |

[LLM_GUIDE.md](https://github.com/zulfiqarahmadkhan/synapse3d/blob/main/LLM_GUIDE.md) is the whole API on one page. [SPEC_REVIEW.md](https://github.com/zulfiqarahmadkhan/synapse3d/blob/main/SPEC_REVIEW.md) lists where this build departs from the original specification and why. Runnable scenes are in `examples/`; `python examples/tour.py` films most features and `python examples/cinema.py` makes two film-like shots.

Everything above the basic tools (numpy, scipy, manifold3d, trimesh, wgpu, pygfx) is this library's own code. Nothing calls Blender, Manim, VTK or Open3D.

## Known limits

- In the fast renderer glass does not bend light and reflections come from the environment only. Use `realistic=True` for both.
- The realistic renderer has no light patterns under glass from small lamps, and light bounces at most six times. Fog scatters light once.
- The fast renderer ignores fog, relief, puddles, skin and varnish. Trees and grass do not sway.
- Cloth does not collide with itself. There is fur but no long combed hair, no flowing liquid (water is a moving surface) and no smoke simulation.
- Changing shapes and changing colours are not written to glTF (you get a warning). Render a video instead.
- `estimate_normals` and `reconstruct` need walls thicker than the distance between points.
- `Formula` understands a small part of LaTeX: fractions, roots, powers, indices, sums, integrals, Greek letters.
- glTF cannot animate opacity, so `fade_to` is missing from exported files (you get a warning).
- Physics treats every mesh as its convex hull: a ball cannot fall into a mug.
- For overlapping concave shapes, the reported overlap always separates the objects but can be slightly longer than the minimum.
- The first render in a process takes a few seconds while the GPU starts up.

## Tests

```bash
bash run_checks.sh
```

This runs the CPU tests, GPU tests, type check and lint side by side.

## License

MIT, see LICENSE.
