# Synapse3D in one page

Units: metres, seconds, degrees. Y is up, +X is right, **+Z is the front of an object**. Cameras and lights look along their -Z.
Shapes are centred on their origin. Never compute heights by hand: use `place_on`.

## Workflow

1. Build objects, place them relative to each other, and `add_to(scene)`.
2. `r = scene.inspect()`; if `not r.ok`, read `r.summary()` and apply each `Fix:`.
3. Schedule animation, then check `scene.inspect_timeline()`.
4. `scene.render_diagnostic("check.png")` and look at the picture.
5. Render or export.

```python
import synapse3d as s3d
from synapse3d import procedural as make

scene = s3d.Scene(resolution=(640, 360), fps=30, background="#0f172a").add_studio_lighting()
floor = s3d.Plane(8, s3d.Material.matte("#334155"), name="floor").add_to(scene)
desk = make.table(1.6, 0.8, name="desk").place_on(floor).add_to(scene)
lamp = make.lamp().place_on(desk, offset=(-0.55, -0.2)).add_to(scene)
ball = s3d.Sphere(0.08, "tomato", name="ball").place_on(desk, offset=(0.5, 0.1)).add_to(scene)
r = scene.inspect()
if not r.ok:
    print(r.summary())
```

## Shapes

```python
import synapse3d as s3d

s3d.Box((1, 0.5, 0.3)); s3d.RoundedBox(0.4, radius=0.03); s3d.Sphere(0.5); s3d.Plane((10, 8))
s3d.Cylinder(radius=0.1, height=1); s3d.Cone(0.3, 1, top_radius=0.1); s3d.Capsule(0.1, 0.6); s3d.Torus(0.5, 0.1)
s3d.Text3D("Hello", size=0.3, depth=0.05)
s3d.Extrude([(0, 0), (1, 0), (0, 1)], height=0.2, bevel=0.01)     # floor plan (x, y) -> world (x, -z)
s3d.Revolve([(0, 0), (0.3, 0), (0.1, 0.5), (0, 0.5)])             # outline (radius, height)
s3d.Loft([s3d.rectangle(1, 1), s3d.circle(0.3)], height=1)
s3d.Sweep(s3d.circle(0.03), [(0, 0, 0), (0.5, 0.5, 0), (1, 0, 0)])

cup = s3d.Cylinder(0.05, 0.1).subtract(s3d.Cylinder(0.044, 0.1).translate(y=0.008))   # returns a NEW mesh
fence = s3d.Box((0.05, 1, 0.05)).linear_array(8, (0.2, 0, 0))
handle = s3d.Box(0.2).bevel(0.02)
```

Booleans and modifiers return a new detached mesh; add the result, not the original. Group parts with
`s3d.Group("name").add(a, b)`; a group is placed and checked as one object.

Ready-made (`s3d.procedural`): `table chair bookshelf lamp room terrain gear stairs mug`.
Materials (`s3d.Material`): `matte plastic ceramic rubber glass glow metal("gold") wood("oak") marble checker grid noise`. A colour string also works.

## Placement

| Call | Result |
| --- | --- |
| `a.place_on(b, offset=(x, z), align="center")` | a rests on the real surface of b; `align` can be `"left"`, `"front_right"`, ... |
| `a.place_next_to(b, "right", gap=0.05)` | beside b with that exact gap; sides follow b's own axes |
| `a.attach_to(b, "top_center", own_socket="bottom_center")` | a becomes part of b and follows it |
| `b.add_socket("hand", (0, 0.5, 0))` | define an attachment point in local coordinates |
| `a.facing(b)` / `a.look_at(b)` | turn upright toward b / aim exactly |
| `a.align_with(b, "top", "center_x")`, `s3d.distribute([a, b, c], "x", gap=0.1)` | line up / space out |
| `a.translate(x, y, z)`, `a.rotate(x, y, z)`, `a.place_at((x, y, z))` | manual control |
| `scene.resolve_collisions()` | push overlapping objects apart |

Positions to read: `a.top_center`, `bottom_center`, `front_center`, `left_center`, `center`, `bounds.min`, `bounds.max`, `size`.
`a.set_floating()` says that hanging in the air is intended. `a.set_fixed()` marks scenery that needs no support.

## Animation

Actions do nothing until scheduled. `play` appends to the end of the timeline; `at=` picks a time.

```python
import synapse3d as s3d

scene = s3d.Scene()
floor = s3d.Plane(6).add_to(scene)
table = s3d.procedural.table().place_on(floor).add_to(scene)
box = s3d.Box(0.2, "gold", name="box").place_on(floor, offset=(1.5, 0)).add_to(scene)

scene.play(box.animate.move_to(table.top_center, duration=1.2, ease="cubic_in_out", arc=0.3))   # lands ON the table
scene.parallel([box.animate.rotate_by((0, 360, 0), 1.0), box.animate.scale_to(1.2, 1.0)])
scene.wait(0.3)
scene.play(box.animate.move_by((0.3, 0, 0), 0.5).then(box.animate.move_by((-0.3, 0, 0), 0.5)))
scene.parallel([scene.camera.animate.orbit(table.center, angle=60, duration=3)], at=0)

arm = s3d.Limb((0.4, 0.35), radius=0.03, name="arm").place_at((-1.5, 0, 0)).add_to(scene)
scene.play(arm.reach_for((-1.2, 0.5, 0.2), duration=1.0), at=0)
print(scene.inspect_timeline().summary())
```

- `move_to((x, y, z))` moves the **origin**; `move_to(table.top_center)` or `move_to(table)` rests the object on top.
- Also: `spring_to`, `follow_path(points, orient_to_path=True)`, `rotate_to`, `look_at(node)` (keeps tracking), `fade_to`, `keyframes({0: ..., 1: ...}, "position")`.
- Many objects: `scene.stagger(objs, lambda o: o.animate.move_by((0, 1, 0), 0.5), delay=0.1)`.
- One object cannot run two moves (or two rotations) at once. Finish placing objects before animating them.
- Camera: `scene.camera.animate.zoom_to(25)`, `scene.camera.clip = (0.01, 500)`, or whole shots with `scene.film` below.
- Easings: `linear smooth quad_in/out/in_out cubic_in/out/in_out back_in back_out elastic bounce spring`.
- Physics: `scene.simulate(2.0, objects=[box], velocities={"box": (1, 0, 0)})` bakes a drop into the timeline.

## Bending and repairing meshes

Each of these returns a new mesh.

```python
import numpy as np
import synapse3d as s3d

pillar = s3d.Box((0.3, 1.5, 0.3)).twist(180).taper(0.6)
arch = s3d.Box((0.2, 2, 0.2)).bend(180)
rock = s3d.Sphere(0.5).displace(0.1, scale=0.3)                      # or displace(lambda points: heights)
wave = s3d.Box((2, 0.1, 1)).reshape(lambda p: p + np.column_stack([0 * p[:, 0], 0.1 * np.sin(5 * p[:, 0]), 0 * p[:, 0]]))
light = rock.simplify(faces=800)                                     # fewer triangles, same look
soft = s3d.Box(1).subdivision_surface(3)                             # rounds a coarse shape
clean = rock.repair()                                                # welds, fixes directions, closes holes
even = rock.remesh(40)                                               # rebuilds as one closed skin
painted = rock.color_by("y", "terrain")                              # also a list of values or f(points)
rings = rock.contour_lines("y", count=8)

m = rock.mass_properties()                                           # volume, area, center, inertia
hit = rock.ray_cast((0, 5, 0), (0, -1, 0))                           # hit.position, hit.normal, hit.distance or None
outline = rock.section("y", 0.1)                                     # list of closed lines
```

Colour maps: `viridis heat coolwarm terrain gray`, or a list of colours.

## Smooth blended shapes and volumes

```python
import numpy as np
import synapse3d as s3d

body = s3d.SDF.sphere(0.4).blend(s3d.SDF.capsule((0, 0.3, 0), (0, 0.9, 0), 0.1), softness=0.15)
body = body.cut(s3d.SDF.box((0.2, 0.2, 1)), softness=0.03)           # also a | b, a & b, a - b, shell, repeat, move, turn
mesh = body.mesh(resolution=64, material="tomato")                   # a normal closed mesh

field = s3d.Volume.from_function(lambda p: np.exp(-3 * (p ** 2).sum(axis=1)), low=(-1, -1, -1), high=(1, 1, 1))
shell = field.isosurface(0.5, inside="above")                        # solid where the value is above 0.5
cut = field.slice("y", colormap="heat")
```

## Changing shape, colour and bones over time

```python
import numpy as np
import synapse3d as s3d

scene = s3d.Scene()
box = s3d.Box(0.5, "tomato").set_floating().add_to(scene)
scene.play(box.animate.morph_to(s3d.Sphere(0.4, "gold"), 1.0))       # the target need not be in the scene
scene.play(box.animate.color_to("skyblue", 0.5))
line = s3d.Curve([(0, 0, 0), (1, 1, 0), (2, 0, 0)], 0.02).add_to(scene)
scene.play(line.animate.reveal(1.0))                                 # draws the curve on
jelly = s3d.Sphere(0.3).place_at((0, 2, 0)).set_floating().add_to(scene)
scene.play(jelly.animate.deform(lambda p, t: p * (1, 1 + 0.2 * np.sin(6 * t), 1), 2.0))

arm = s3d.SDF.capsule((0, 0, 0), (0, 1, 0), 0.08).mesh(40, name="arm").place_at((-1, 0, 0)).add_to(scene)
rig = s3d.Rig(arm, {"upper": ((0, 0, 0), (0, 0.5, 0)), "lower": ((0, 0.5, 0), (0, 1, 0), "upper")})   # start, end, parent
scene.play(rig.pose_to({"lower": (0, 0, -70)}, 0.6))
scene.play(rig.reach_for("lower", (-0.6, 0.6, 0.2), 0.6))

box.add_updater(lambda node, t: setattr(node, "quaternion", line.quaternion))   # runs at every frame; use only t and the scene
```

## Cloth, rope and jelly

```python
import synapse3d as s3d

scene = s3d.Scene(fps=20)
floor = s3d.Plane(5).add_to(scene)
ball = s3d.Sphere(0.3).place_on(floor).add_to(scene)
sheet = s3d.Cloth((1, 1), "tomato", resolution=14).place_at((0, 0.8, 0)).add_to(scene)
scene.simulate_soft(sheet, 1.0, at=0)                                          # falls over everything in the scene
flag = s3d.Cloth((1, 0.6), upright=True, resolution=10, name="flag").place_at((2, 1.5, 0)).add_to(scene)
scene.simulate_soft(flag, 1.0, pins=["left"], wind=(5, 0, 0), colliders=[], at=0)
rope = s3d.Rope((-2, 1.5, 0), (-1, 1.5, 0), slack=0.2).add_to(scene)
scene.simulate_soft(rope, 1.0, pins=["start", "end"], colliders=[], at=0)
jelly = s3d.Sphere(0.2, segments=24).place_at((-1.5, 0.6, 1)).add_to(scene)
scene.simulate_soft(jelly, 1.0, pressure=1, stretch=0.6, colliders=[floor], at=0)
```

Pins: `left right top bottom` and the corners `top_left`..., or a function of the points. Pinned points travel with `follow=node`.

## Characters

```python
import synapse3d as s3d
from synapse3d import characters as ch

scene = s3d.Scene()
floor = s3d.Plane(12).add_to(scene)
fox = ch.Animal("fox").place_on(floor).add_to(scene)                  # mouse rabbit fox cat bear panda; also ch.Duck(), ch.Elephant()
ana = ch.Human(shirt="tomato", hair="#222222", long_hair=True, name="ana").place_on(floor, offset=(-2, 0)).add_to(scene)
scene.play(ana.walk_to(fox, stop=0.8))                                # the time follows from the distance
scene.parallel([fox.look_toward(ana), fox.feel("happy"), ana.wave(1.5)])   # neutral happy joy sad worried surprised
scene.parallel([fox.jump(0.3), ana.talk(1.0), ana.nod()])
scene.play(ana.turn_to((0, 0, 5)))
scene.play(ana.pose_to({"left_arm": (0, 0, 60)}))                     # joints: ana.rig.names
cup = s3d.Sphere(0.04, "gold").add_to(scene)
ana.hold(cup)
```

## Weather, fire, water and camera shots

```python
import synapse3d as s3d
from synapse3d import effects as fx

scene = s3d.Scene(background=("#5d7f9f", "#e8eef2")).add_studio_lighting()      # sky from top to bottom
floor = s3d.Plane(20).add_to(scene)
roof = s3d.Box((2, 0.1, 2)).place_at((0, 2, 0)).set_floating().add_to(scene)
fx.rain((6, 6), 300, shelters=[roof]).add_to(scene)                   # stays dry under the roof
fx.fire((0, 0, 0), 0.5).add_to(scene); fx.smoke((0, 0.5, 0)).add_to(scene)      # also snow fountain sparks confetti
sea = fx.Water((8, 4), waves=0.08).place_at((0, 0, 5)).add_to(scene)
boat = s3d.Box((0.5, 0.2, 0.3), "crimson").set_floating().add_to(scene)
boat.add_updater(lambda b, t: setattr(b, "position", (0, sea.height_at(0, 0, t), 5)))

scene.film([
    s3d.Shot(2, eye=(0, 1.5, 6), look=roof),                          # hard cut between shots
    s3d.Shot(2, eye=(3, 1, 9), look=boat, to_eye=(1, 1, 8), to_fov=25, shake=0.3),
])                                                                    # follow=node makes eye travel with that node
```

Effects are drawn but ignored by `inspect()`; `node.set_ghost()` does the same for your own objects.

## Graphs, formulas and data

```python
import numpy as np
import synapse3d as s3d

scene = s3d.Scene()
axes = s3d.Axes((-4, 4), (-1, 1), size=(3, 1.5, 1)).add_to(scene)
curve = axes.plot(np.sin)
axes.area(np.sin, (0, np.pi)); axes.marker(np.pi / 2, 1)
scene.play(curve.animate.reveal(1.5))
hill = s3d.Axes((-2, 2), (0, 1), (-2, 2)).place_at((4, 0, 0)).add_to(scene).surface(lambda x, z: np.exp(-x * x - z * z))
s3d.Formula(r"\frac{a^2 + b}{\sqrt{c}} = \sum_{i=1}^{n} x_i", size=0.2).place_at((0, 1.5, 0)).add_to(scene)
counter = s3d.Counter(0, suffix=" km").place_at((0, 2, 0)).add_to(scene)
scene.play(counter.count_to(384400, 2))
s3d.bar_chart([3, 7, 5], ["A", "B", "C"]).place_at((-4, 0, 0)).add_to(scene)

field = lambda p: np.column_stack([-p[:, 2], 0 * p[:, 0], p[:, 0]])
s3d.streamlines(field, [[0.5, 0, 0], [0.8, 0, 0]], length=2); s3d.arrows([[0, 0, 0]], [[0, 1, 0]])
s3d.scatter(np.random.rand(50, 3), 0.02, values=np.arange(50)); s3d.height_map(np.random.rand(20, 20)); s3d.color_bar(0, 10, "viridis", "speed")

scan = s3d.PointCloud.from_mesh(s3d.SDF.ellipsoid((0.5, 0.3, 0.2)).mesh(40), 3000)   # or load("scan.ply"), from_depth(image, fov=60)
scan = scan.downsample(0.02).remove_outliers().estimate_normals()
plane = scan.find_plane(0.01); labels = scan.cluster(0.05)
solid = scan.reconstruct(40)                                          # closed mesh from points
dots = scan.color_by("y").to_mesh(0.01)
```

`a.align_to(b)` finds the rotation and shift between two scans (`.matrix`, `.overlap`).

## Inspection codes

| Code | Meaning | Usual fix |
| --- | --- | --- |
| `COLLISION` | two objects share volume | apply `move_first_by`, or `resolve_collisions()` |
| `FLOATING`, `NO_FLOOR` | nothing holds the object up | `place_on(...)` or `set_floating()` |
| `FLOATING_SUPPORT` | it rests on something that floats | fix the lowest object |
| `UNSTABLE` | centre of mass is outside the support | move it inward |
| `OUT_OF_VIEW`, `CLIPPED`, `OCCLUDED` | the camera does not see it well | `scene.camera.frame(obj)` or move the camera |
| `UNSCHEDULED_ACTION` | an action was created but never played | pass it to `scene.play(...)` |

Every library error is an `s3d.SynapseError` with `.suggestion`, `.details` and `.to_dict()`.

## Output

```python
import synapse3d as s3d

scene = s3d.Scene(resolution=(320, 180), fps=10).add_studio_lighting()
s3d.Sphere(0.3, "tomato").place_on(s3d.Plane(4).add_to(scene)).add_to(scene)
scene.camera.place_at((2, 1.5, 2)).look_at((0, 0.3, 0))
scene.render_image("still.png")
scene.render_diagnostic("sheet.png")            # camera, top, side, labelled wireframe
scene.render_video("clip.mp4", duration=0.5)    # also .webm and .gif; strict=True refuses broken scenes
scene.export_gltf("scene.glb")                  # animated
scene.export_mesh("scene.stl")                  # static
```

### Realistic pictures

`realistic=True` follows real light paths: true reflections, bent light in glass, soft shadows, and glowing objects that light the room.

```python
import synapse3d as s3d

scene = s3d.Scene(resolution=(160, 90), fps=10).add_studio_lighting()
floor = s3d.Plane(4).add_to(scene)
ball = s3d.Sphere(0.3, s3d.Material.glass()).place_on(floor).add_to(scene)
scene.camera.place_at((1.5, 1, 1.5)).look_at(ball)
scene.render_image("real.png", realistic=True, quality="draft")                  # draft, good, best or a number of samples
scene.render_image("photo.png", realistic=True, quality=16, aperture=0.03, focus=ball)   # blurred background
scene.render_video("real.mp4", duration=0.2, realistic=True, quality=8)
```

Here point and spot lights fade with distance (`intensity` is the brightness at 1 m); in the fast renderer they do not fade,
so raise `intensity` for far lamps. `light.radius` and `light.softness` set how soft the shadows are.

### Cinematic pictures

Four things make a picture look like film: real daylight or a few strong lamps, some mist, rich surfaces, and a `look`.

```python
import synapse3d as s3d
from synapse3d import characters as ch
from synapse3d import procedural as make

M = s3d.Material
scene = s3d.Scene(resolution=(160, 90), fps=12)
scene.set_sun(elevation=15, azimuth=150, haze=2, clouds=0.4)     # low sun behind the scene (camera looks toward -Z): glowing edges
scene.set_fog(0.05, height=4)                                    # mist with beams of light; density per metre
ground = s3d.Plane(60, M.noise("#2f3018", "#4b4a26")).add_to(scene)
make.grass(4, blades=3000, flowers=20).add_to(scene)
make.tree(5, "oak", leaves=1500).place_at((-2, 0, -3)).add_to(scene)      # oak birch pine autumn bare
make.rock(0.6).place_at((1.2, 0, -0.5)).add_to(scene)
fox = ch.Animal("fox").place_on(ground).add_to(scene).furry(density=4000)  # leave density out for full fur
scene.play(fox.walk_to((0.5, 0, 0.5)))
scene.camera.place_at((0.4, 0.9, 3.5)).look_at(fox)
scene.render_image("film.png", time=0.4, realistic=True, quality=8, look="film", aperture=0.01, focus=fox)
scene.render_video("film.mp4", duration=0.2, realistic=True, quality=8, look="warm", shutter=0.5)     # 0.5 = film motion blur
```

- Looks: `film clean warm cold dream noir blockbuster`, or `s3d.Look.preset("film", exposure=0.8, bloom=0.1, bars=2.39)`. `exposure` counts in stops.
- Surfaces: `M.surface("brick")`, also `tiles planks concrete asphalt fabric leather bark plaster`; `M.surface("asphalt", wet=0.45)` has puddles.
- Materials: `M.skin() M.wax() M.jade() M.velvet() M.car_paint()`; single fields: `coat sheen subsurface scatter bump wet`.
- `mesh.grow_fur(0.03, density=60_000, color=None, comb=(0, -0.8, 0))` works on any rigid mesh.
- Night: `scene.set_environment("none")`, `M.glow(color, 10)` signs, a strong spot light behind the subject, fog and wet asphalt.
- Lamps and signs belong on the far side of the subject. If a face is too dark, add a glowing box behind the camera, as film crews do.
- Time: seconds per frame, not frames per second. Try `quality="draft"` first. `examples/cinema.py` has two complete scenes.
