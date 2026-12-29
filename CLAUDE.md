# AgentRig — operating notes

Standalone multi-stage AI + pure-Rust (`agentrig-kit`) 3D/2D asset generation,
rigging, refinement, and multi-engine verification pipeline (`direct_mesh`).

---

## Standing rules

1. **All processing runs on CI.** Every recipe is exported through `direct_mesh`,
   verified in Blender 4.5, Godot 4.4, and three.js, judged, and ranked on
   GitHub Actions runners.
2. **Never push while CI is running on the same branch.** `concurrency` has
   `cancel-in-progress: true`, so a new push cancels the in-flight run and its
   artifacts vanish mid-upload. Wait for completion before pushing.
3. **Branch -> PR -> merge on green.** Automated skill/recipe promotions open
   a PR into `main` rather than pushing directly.

## Layout

- `kit/agentrig-kit/`: Pure-Rust procedural sculptor, PBR texture baker, UV/tangent grafter, mesh polisher, and geometric critic (`cargo build --manifest-path kit/Cargo.toml --release`).
- `os/`: Bare-metal Rust `no_std` AI unikernel (`agentos-ai` + `agentos-kernel`).
- `verify/run_pipeline.py`: `direct_mesh` export pipeline -> `.glb`, `.godot.glb`, `.godot.tscn`, `.unity.glb`, `.ue.glb`, `.usda`, `.contact.png`.
- `verify/improve/`: 5-stage scaffold, local TripoSR/GPU 3D integration, VLM critic & evolutionary improve loop.
- `recipes/`: Verified shipped assets (`oak_tree/v1/`, etc.).
- `docs/agentrig/` & `.claude/skills/agentrig/`: Cross-agent AgentRig skill definitions and showcase gallery.
