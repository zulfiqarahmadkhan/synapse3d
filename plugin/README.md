# Synapse3D for Claude Code

This plugin teaches Claude to make 3D scenes, pictures, videos and models with the Synapse3D Python library. It holds one skill with the full guide to the library and a tested way of working: build the scene, check the layout, look at test pictures, then render.

## Install

```text
/plugin marketplace add zulfiqarahmadkhan/synapse3d
/plugin install synapse3d@synapse3d
```

You also need Python 3.11 or newer and a graphics driver with Vulkan, Metal or DirectX 12. Claude installs the library with `pip install synapse3d` when it is missing.

## Use

Ask in plain words, or type `/synapse3d:synapse3d` first:

- "Make a 5 second video of a fox walking through a misty forest."
- "Show this formula and its graph in 3D."
- "Model a desk with a lamp and export it as GLB."

The plugin has no hooks, servers or tracking. It only contains text that Claude reads.
