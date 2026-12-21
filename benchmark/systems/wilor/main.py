"""Run CVPR 2025 WiLoR 3D hand pose estimation on the 3D Hand Pose Benchmark.

Usage (from benchmark/systems/wilor/):
    python main.py

Produces:
    - cvpr2025.npy       (3, 261, 6, 21, 3) float32  — 21-keypoint 3D poses (meters)
    - cvpr2025_mano.npz  mano_pose: (3, 261, 6, 15, 3) float32 — 15-joint MANO rotations
"""

from __future__ import annotations

import argparse
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image


def _install_chumpy_stub_if_needed() -> None:
    """Allow loading MANO_RIGHT.pkl on Python 3.12+ without building legacy chumpy."""
    try:
        import chumpy  # noqa: F401
        return
    except ImportError:
        pass
    import scipy.sparse  # noqa: F401

    ch = types.ModuleType("chumpy")
    ch_ch = types.ModuleType("chumpy.ch")
    ch_re = types.ModuleType("chumpy.reordering")

    class _Ch:
        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)
            elif isinstance(state, tuple):
                for item in state:
                    if isinstance(item, dict):
                        self.__dict__.update(item)

        def _raw(self):
            d = object.__getattribute__(self, "__dict__")
            arr = d.get("x", d.get("a", np.array([])))
            return np.asarray(arr)

        def __array__(self, dtype=None):
            arr = self._raw()
            return arr.astype(dtype) if dtype is not None else arr

        @property
        def r(self):
            return self._raw()

        @property
        def shape(self):
            return self._raw().shape

        @property
        def dtype(self):
            return self._raw().dtype

        def astype(self, dt):
            return self._raw().astype(dt)

        def __getitem__(self, idx):
            return self._raw()[idx]

        def __len__(self):
            return len(self._raw())

        def reshape(self, *args, **kwargs):
            return self._raw().reshape(*args, **kwargs)

        def ravel(self, *args, **kwargs):
            return self._raw().ravel(*args, **kwargs)

    ch.Ch = _Ch
    ch_ch.Ch = _Ch
    ch_re.Select = _Ch
    ch_re.Concatenate = _Ch
    import sys

    sys.modules["chumpy"] = ch
    sys.modules["chumpy.ch"] = ch_ch
    sys.modules["chumpy.reordering"] = ch_re
    for attr, val in [
        ("bool", bool),
        ("int", int),
        ("float", float),
        ("str", str),
        ("object", object),
        ("complex", complex),
        ("unicode", str),
    ]:
        if not hasattr(np, attr):
            setattr(np, attr, val)


def make_wilor_patch(pil_img: Image.Image, crop_scale: float = 1.65, out_size: int = 256) -> np.ndarray:
    """Composite an RGBA hand onto white with a square crop centered on its alpha bbox (BGR uint8)."""
    arr = np.array(pil_img.convert("RGBA"))
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 10)
    if len(xs) == 0:
        h, w = arr.shape[:2]
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    side = max(int(round(max(bw, bh) * crop_scale)), 32)
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2

    rgb = arr[:, :, :3].astype(np.float32)
    a = (alpha.astype(np.float32) / 255.0)[:, :, None]
    comp = np.clip(rgb * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)

    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    sx0, sy0 = cx - side // 2, cy - side // 2
    dx0, dy0 = max(0, -sx0), max(0, -sy0)
    ix0, iy0 = max(0, sx0), max(0, sy0)
    ix1, iy1 = min(comp.shape[1], sx0 + side), min(comp.shape[0], sy0 + side)
    w_copy, h_copy = ix1 - ix0, iy1 - iy0
    if w_copy > 0 and h_copy > 0:
        canvas[dy0 : dy0 + h_copy, dx0 : dx0 + w_copy] = comp[iy0:iy1, ix0:ix1]

    patch_rgb = cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_AREA)
    # WiLoR forward() calls x.flip(dims=[-1]), expecting BGR input.
    return patch_rgb[:, :, ::-1].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WiLoR on the 3D Hand Pose Benchmark.")
    parser.add_argument("--hands-dir", type=Path, default=Path(__file__).resolve().parents[2] / "hands")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parent / ".wilor_cache")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    _install_chumpy_stub_if_needed()
    from wilor_mini.models.wilor import WiLor

    repo_id = "warmshao/WiLoR-mini"
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["mano_mean_params.npz", "MANO_RIGHT.pkl", "wilor_final.ckpt"]:
        target = args.cache_dir / "pretrained_models" / fname
        if not target.exists():
            print(f"Downloading {fname} from {repo_id}...", flush=True)
            hf_hub_download(
                repo_id=repo_id,
                subfolder="pretrained_models",
                filename=fname,
                local_dir=str(args.cache_dir),
            )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Loading WiLoR on {device}...", flush=True)
    model = WiLor(
        mano_model_path=str(args.cache_dir / "pretrained_models" / "MANO_RIGHT.pkl"),
        mano_mean_path=str(args.cache_dir / "pretrained_models" / "mano_mean_params.npz"),
        focal_length=5000,
        image_size=256,
    )
    ckpt = torch.load(
        str(args.cache_dir / "pretrained_models" / "wilor_final.ckpt"),
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval().to(device)

    hs_dirs: list[Path] = []
    for grp in sorted(args.hands_dir.iterdir()):
        if grp.is_dir():
            for sub in sorted(grp.iterdir()):
                if sub.is_dir():
                    hs_dirs.append(sub)
    assert len(hs_dirs) == 261, f"Expected 261 handshapes, got {len(hs_dirs)}"

    crop_scales = [1.35, 1.65, 2.00]
    poses_out = np.zeros((len(crop_scales), 261, 6, 21, 3), dtype=np.float32)
    mano_out = np.zeros((len(crop_scales), 261, 6, 15, 3), dtype=np.float32)

    items: list[tuple[int, int, Path]] = []
    for hs_idx, d in enumerate(hs_dirs):
        imgs = sorted(p for p in d.iterdir() if p.suffix.lower() == ".png")
        for ori_idx, img_p in enumerate(imgs[:6]):
            items.append((hs_idx, ori_idx, img_p))

    t0 = time.monotonic()
    with torch.no_grad():
        for ci, cscale in enumerate(crop_scales):
            patches, meta = [], []
            for hs_idx, ori_idx, img_p in items:
                patches.append(make_wilor_patch(Image.open(img_p), crop_scale=cscale))
                meta.append((hs_idx, ori_idx))
                if len(patches) == args.batch_size:
                    x = torch.from_numpy(np.stack(patches)).to(device=device, dtype=torch.float32)
                    out = model(x)
                    kp3d = out["pred_keypoints_3d"].cpu().numpy()
                    hp = out["hand_pose"].cpu().numpy().reshape(-1, 15, 3)
                    for k, (hi, oi) in enumerate(meta):
                        poses_out[ci, hi, oi] = kp3d[k]
                        mano_out[ci, hi, oi] = hp[k]
                    patches.clear()
                    meta.clear()
            if patches:
                x = torch.from_numpy(np.stack(patches)).to(device=device, dtype=torch.float32)
                out = model(x)
                kp3d = out["pred_keypoints_3d"].cpu().numpy()
                hp = out["hand_pose"].cpu().numpy().reshape(-1, 15, 3)
                for k, (hi, oi) in enumerate(meta):
                    poses_out[ci, hi, oi] = kp3d[k]
                    mano_out[ci, hi, oi] = hp[k]
            print(f"  crop {ci + 1}/{len(crop_scales)} (scale={cscale}) done in {time.monotonic() - t0:.1f}s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "cvpr2025.npy", poses_out)
    np.savez_compressed(args.out_dir / "cvpr2025_mano.npz", mano_pose=mano_out)
    print(f"Saved {args.out_dir / 'cvpr2025.npy'} {poses_out.shape} and cvpr2025_mano.npz {mano_out.shape}", flush=True)


if __name__ == "__main__":
    main()
