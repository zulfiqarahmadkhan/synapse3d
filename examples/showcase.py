"""A furnished room: procedural furniture, relational layout, a hop, an IK arm, a stagger and physics."""

import synapse3d as s3d
from synapse3d import procedural as make

scene = s3d.Scene(resolution=(1280, 720), fps=30, background="#20242c")
scene.add_studio_lighting(intensity=0.9)

room = make.room(5, 4, 2.6).add_to(scene)
ground = room.children[0]
table = make.table(1.5, 0.8).place_on(ground, offset=(0.3, -0.5)).add_to(scene)
chair = make.chair().place_on(ground, offset=(0.3, 0.45)).facing(table).add_to(scene)
shelf = make.bookshelf(seed=4).place_on(ground, align="back", offset=(-1.4, 0.12)).add_to(scene)
lamp = make.lamp().place_on(table, offset=(-0.55, -0.2)).add_to(scene)
s3d.Light("point", "#ffd9a0", 0.6, name="bulb_light").attach_to(lamp, "bulb")
mug = make.mug().place_on(table, offset=(0.1, 0.15)).add_to(scene)

arm = s3d.Limb((0.34, 0.3), radius=0.028, material=s3d.PBRMaterial.plastic("#f59e0b"),
               joint_material=s3d.PBRMaterial.metal("steel"), name="arm")
base = s3d.Cylinder(0.07, 0.05, s3d.PBRMaterial.metal("iron"), "arm_base").place_on(table, offset=(0.55, -0.15)).set_fixed().add_to(scene)
arm.attach_to(base, "top_center")
arm.pose(base.top_center + (-0.05, 0.5, 0.1))

blocks = [s3d.RoundedBox(0.09, 0.01, s3d.PBRMaterial.hue(i, 5), f"block_{i + 1}") for i in range(5)]
for i, b in enumerate(blocks):
    b.place_on(table, offset=(-0.35 + 0.12 * i, 0.3)).add_to(scene)
sign = s3d.Text3D("Synapse3D", 0.32, 0.04, s3d.PBRMaterial.metal("gold"), "sign")
sign.place_at((0.6, 1.75, -1.95)).set_floating().add_to(scene)

scene.camera.place_at((2.9, 1.9, 3.1)).look_at((0.0, 0.85, -0.5))
report = scene.inspect()
print(report.summary())

if __name__ == "__main__":
    scene.play(arm.reach_for(mug.top_center + (0.0, 0.07, 0.0), duration=1.2))
    scene.play(arm.reach_for(base.top_center + (-0.05, 0.5, 0.1), duration=0.8))
    scene.stagger(blocks, lambda b: b.animate.move_by((0, 0.12, 0), 0.3, "quad_out").then(
        b.animate.move_by((0, -0.12, 0), 0.4, "bounce")), delay=0.1, at=0.2)
    scene.parallel([scene.camera.animate.orbit((0, 0.85, -0.5), angle=-22, duration=2.0)], at=0.0)
    scene.render_diagnostic("output/showcase_sheet.png")
    scene.render_image("output/showcase.png", time=1.2)
    scene.export_gltf("output/showcase.glb")
    scene.render_video("output/showcase.mp4")
    print(scene.inspect_timeline(8).summary())
