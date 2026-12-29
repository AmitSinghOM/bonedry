#!/usr/bin/env python3
"""Optimized TripoSR inference runner for CPU and single-GPU local generation.

Speeds up CPU inference & marching-cubes extraction without changing raw coordinate conventions:
- Sets OMP / MKL / OpenBLAS thread counts and torch intra-op parallelism before importing torch.
- Wraps both triplane encoding and marching-cubes extraction in `torch.inference_mode()`.
- Chooses memory-adaptive `chunk_size` (16384 when >= 8 GiB RAM, else 8192) for vectorized
  density queries, plus `--mc-resolution 256` on CPU for crisp detail cleanly under budget.
- Exports TripoSR's raw canonical mesh to `<output-dir>/0/mesh.glb` so downstream
  `hybrid_front.prepare_neural_full_glb(..., source_backend="triposr")` applies exact
  orientation normalization, Rust `agentrig-kit polish`, and PBR + normal map baking.
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
import time
from pathlib import Path


def _configure_cpu_env() -> int:
    threads = max(1, int(os.cpu_count() or 2))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    return threads


def _detect_ram_gib() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return (pages * psize) / (1024.0 ** 3)
    except Exception:
        pass
    return 0.0


def pick_chunk_size(device: str, ram_gib: float | None = None, explicit: int | None = None) -> int:
    """Choose vectorized renderer chunk size based on host RAM & device."""
    if explicit is not None and explicit > 0:
        return int(explicit)
    if device.startswith("cuda"):
        return 8192
    gb = _detect_ram_gib() if ram_gib is None else float(ram_gib)
    return 16384 if gb >= 8.0 else 8192


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Optimized TripoSR runner for CPU & GPU")
    ap.add_argument("--triposr-dir", required=True, help="Path to TripoSR repository checkout")
    ap.add_argument("--image", required=True, help="Path to foreground reference image")
    ap.add_argument("--output-dir", required=True, help="Output directory (writes <output-dir>/0/mesh.glb)")
    ap.add_argument("--device", default="cpu", help="Torch device (e.g. cpu, cuda:0)")
    ap.add_argument("--mc-resolution", type=int, default=256, help="Marching-cubes resolution (default: 256)")
    ap.add_argument("--chunk-size", type=int, default=0, help="Renderer chunk size (0 = auto)")
    ap.add_argument("--foreground-ratio", type=float, default=0.85, help="Foreground crop ratio (default: 0.85)")
    ap.add_argument("--no-remove-bg", action="store_true", help="Skip rembg background matting")
    ap.add_argument(
        "--pretrained-model",
        default="stabilityai/TripoSR",
        help="HF repo or local checkpoint directory (default: stabilityai/TripoSR)",
    )
    return ap


def _prepare_image(image_path: Path, foreground_ratio: float, remove_bg: bool):
    import numpy as np
    from PIL import Image
    from tsr.utils import remove_background, resize_foreground

    img = Image.open(image_path)
    has_meaningful_alpha = False
    if img.mode in ("RGBA", "LA") or ("transparency" in img.info):
        rgba = img.convert("RGBA")
        alpha = np.asarray(rgba)[:, :, 3]
        if int(alpha.min()) < 245:
            has_meaningful_alpha = True
        img = rgba
    if remove_bg and not has_meaningful_alpha:
        try:
            import rembg

            session = rembg.new_session()
            img = remove_background(img, session)
        except Exception:
            img = img.convert("RGBA")
    else:
        img = img.convert("RGBA")

    img = resize_foreground(img, float(foreground_ratio))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.shape[2] == 4:
        rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    else:
        rgb = arr[:, :, :3]
    return Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))


def main(argv: list[str] | None = None) -> int:
    threads = _configure_cpu_env()
    args = build_parser().parse_args(argv)

    triposr_dir = Path(args.triposr_dir).resolve()
    if not triposr_dir.is_dir():
        print(f"error: --triposr-dir not found: {triposr_dir}", file=sys.stderr)
        return 2
    img_path = Path(args.image).resolve()
    if not img_path.is_file():
        print(f"error: --image not found: {img_path}", file=sys.stderr)
        return 2

    out_dir = Path(args.output_dir).resolve()
    mesh_dir = out_dir / "0"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    out_glb = mesh_dir / "mesh.glb"

    sys.path.insert(0, str(triposr_dir))
    import torch
    from tsr.system import TSR

    device = str(args.device or "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    if device == "cpu":
        try:
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(max(1, min(4, threads // 2)))
        except Exception:
            pass

    chunk_size = pick_chunk_size(
        device,
        explicit=(args.chunk_size if args.chunk_size > 0 else None),
    )

    t0 = time.perf_counter()
    model_source = args.pretrained_model
    if (triposr_dir / "model.ckpt").is_file() and (triposr_dir / "config.yaml").is_file():
        model_source = str(triposr_dir)

    model = TSR.from_pretrained(
        model_source,
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(chunk_size)
    model.to(device)
    model.eval()
    load_s = time.perf_counter() - t0

    proc_img = _prepare_image(
        img_path,
        foreground_ratio=float(args.foreground_ratio),
        remove_bg=(not args.no_remove_bg),
    )

    t1 = time.perf_counter()
    with torch.inference_mode():
        scene_codes = model([proc_img], device=device)
        encode_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        sig = inspect.signature(model.extract_mesh)
        kwargs: dict[str, object] = {"resolution": int(args.mc_resolution)}
        if "has_vertex_color" in sig.parameters:
            kwargs["has_vertex_color"] = True
            meshes = model.extract_mesh(scene_codes, **kwargs)
        else:
            meshes = model.extract_mesh(scene_codes, True, resolution=int(args.mc_resolution))
    mc_s = time.perf_counter() - t2

    mesh = meshes[0]
    mesh.export(str(out_glb))
    v_cnt = int(len(getattr(mesh, "vertices", ())))
    f_cnt = int(len(getattr(mesh, "faces", ())))
    print(
        f"triposr_fast: device={device} threads={threads} chunk={chunk_size} "
        f"mc={args.mc_resolution} load={load_s:.2f}s encode={encode_s:.2f}s mc_time={mc_s:.2f}s "
        f"verts={v_cnt} tris={f_cnt} -> {out_glb}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
