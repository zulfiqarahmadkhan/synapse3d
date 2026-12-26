---
name: synapse3d
description: Build, check, animate and render 3D scenes in Python with the Synapse3D library. Use when the user wants a 3D picture, animated 3D video or short film, 3D characters or animals, a product or room mock-up, 3D graphs and formulas, or a GLB/STL/OBJ model made from code, or when code imports synapse3d.
---

# Synapse3D

Synapse3D is a Python library: objects are placed relative to each other, the layout is checked as data, then the scene is drawn without a window. [reference.md](reference.md) is the whole API on one page. Read it before writing code, and use only names that appear there or that you have checked in the installed package.

## Set up

1. Test: `python -c "import synapse3d; print(synapse3d.__version__)"`.
2. If it is missing, install it in the project's virtual environment: `pip install synapse3d` (Python 3.11 or newer). Add `"synapse3d[physics]"` only if `scene.simulate()` is needed.
3. If there are several graphics cards, `SYNAPSE3D_ADAPTER=nvidia` (part of a card's name) picks one. `SYNAPSE3D_ADAPTER=cpu` draws without a card, slowly. Headless Linux without a card needs `mesa-vulkan-drivers libvulkan1`.

## Work in this order

1. **Build.** Create objects, place them with `place_on`, `place_next_to`, `attach_to`, and `add_to(scene)`. Never work out heights by hand.
2. **Check the layout.** Run `scene.inspect()`. If it is not `ok`, print `summary()` and apply each `Fix:`.
3. **Animate**, then run `scene.inspect_timeline()`.
4. **Look.** Save `scene.render_diagnostic("check.png")` or a few small `scene.render_image(..., time=t)` pictures and open them. Checks cannot see an ugly picture; you can.
5. **Render** the final picture or video, and look at frames from the start, middle and end before calling it done.

## Rules that save time

- Work small first: low resolution, `quality="draft"`, single frames. Use the full size only when test frames look right.
- `realistic=True` is beautiful but takes seconds for every frame. Time one full-size frame, multiply by the number of frames, and tell the user the estimate before starting a long video. Run it in the background and save each shot to its own file, so a stop does not lose everything.
- Graphics cards slow down when hot, so long videos can take up to twice the estimate.
- +Z is the front of an object. Cameras and lights look along their -Z.
- Booleans and mesh modifiers return a new mesh. Add the result to the scene, not the original.
- Finish placing objects before animating them.
- If a face or subject is too dark in a night scene, add a glowing box behind the camera.
- The library makes no sound. Add audio with another tool afterwards.
- Errors are `SynapseError` and carry `.suggestion`: read it before changing the code.

## Starting point

```python
import synapse3d as s3d
from synapse3d import characters as ch

scene = s3d.Scene(resolution=(640, 360), fps=24, background=("#5d7f9f", "#e8eef2")).add_studio_lighting()
ground = s3d.Plane(12, "#7fae5a", name="ground").add_to(scene)
fox = ch.Animal("fox").place_on(ground).add_to(scene)
ball = s3d.Sphere(0.15, "tomato", name="ball").place_on(ground, offset=(1.5, 0.5)).add_to(scene)

report = scene.inspect()
if not report.ok:
    print(report.summary())

scene.play(fox.walk_to(ball, stop=0.5))
scene.play(fox.feel("happy"))
scene.camera.place_at((1, 1.6, 5)).look_at((0.7, 0.5, 0))
scene.render_image("check.png", time=1.0)     # look at this first
scene.render_video("fox.mp4")
```
