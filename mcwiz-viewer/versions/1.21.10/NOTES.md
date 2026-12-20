# The viewer for Minecraft 1.21.10 (reference)

Depth: the overlay pipeline uses normal depth with `withDepthBias(-0.1f, -1.0f)` (as in the labeling
mod's proposal renderer) instead of a mesh offset, so coplanar faces do not gap. `core.frame` and its
uploads are inside the render error guard.
