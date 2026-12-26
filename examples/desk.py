"""The target example from section 6 of the specification, unchanged apart from the output folder."""

import synapse3d as s3d

# 1. Initialize headless scene with studio lighting
scene = s3d.Scene(resolution=(1280, 720), fps=30, background="#0f172a")
scene.add_studio_lighting(intensity=1.2, shadows=True)

# 2. Build floor and table using semantic primitives & materials
floor = s3d.Plane(size=(10, 10), material=s3d.PBRMaterial.matte("#1e293b")).add_to(scene)

table_top = s3d.RoundedBox(size=(1.6, 0.08, 0.9), radius=0.02, material=s3d.PBRMaterial.wood("oak"))
table_leg = s3d.Cylinder(radius=0.03, height=0.75, material=s3d.PBRMaterial.metal("brushed_steel"))
table = s3d.Group("desk").add(table_top).add_legs(table_leg, inset=0.08).place_on(floor).add_to(scene)

# 3. Create a custom CSG mug & place it on the table without manual Y-math
mug_outer = s3d.Cylinder(radius=0.045, height=0.10)
mug_inner = s3d.Cylinder(radius=0.038, height=0.095).translate(y=0.008)
mug = mug_outer.subtract(mug_inner).with_material(s3d.PBRMaterial.ceramic("#3b82f6"))
mug.name = "coffee_mug"
mug.place_on(table, offset=(-0.3, 0.1)).add_to(scene)

# 4. Run AI/Developer Spatial Audit before rendering
audit = scene.inspect()
assert len(audit.collisions) == 0, f"Layout error: {audit.collisions}"

# 5. Compose declarative motion & camera orbit
cam = scene.camera.place_at((1.8, 1.4, 2.0)).look_at(table.top_center)

scene.parallel([
    mug.animate.move_to(table.top_center, duration=2.0, ease=s3d.Ease.SPRING),
    mug.animate.rotate_by((0, 180, 0), duration=2.0),
    cam.animate.orbit(center=table.top_center, angle=45, duration=3.0, ease=s3d.Ease.CUBIC_IN_OUT),
])

# 6. Export diagnostic grid, 3D glTF model, and final MP4 video
scene.render_diagnostic("output/layout_check.png")
scene.export_gltf("output/desk_scene.glb")
scene.render_video("output/desk.mp4", duration=3.0)
print(scene.inspect_timeline().summary())
