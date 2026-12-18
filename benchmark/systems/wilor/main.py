import argparse
import os
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image as PILImage
from tqdm import tqdm
from ultralytics import YOLO


def _install_chumpy_stub_if_needed() -> None:
    """Allow loading MANO_RIGHT.pkl on Python 3.12+ without building legacy chumpy."""
    try:
        import chumpy  # noqa: F401
        return
    except ImportError:
        pass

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
            return np.asarray(d.get("x", d.get("a", np.array([]))))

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


def pad_image_bgr(transparent_image: PILImage.Image, image_crop_scale: float) -> np.ndarray:
    """Pad transparent hand PNG onto a square white canvas matching mediapipe/main.py."""
    im_size = int(max(transparent_image.size[0], transparent_image.size[1]) * image_crop_scale)
    image = PILImage.new("RGB", (im_size, im_size), (255, 255, 255))
    paste_loc = (
        (im_size - transparent_image.size[0]) // 2,
        (im_size - transparent_image.size[1]) // 2,
    )
    channels = transparent_image.split()
    image.paste(transparent_image, box=paste_loc, mask=channels[3] if len(channels) > 3 else None)
    return np.array(image)[:, :, ::-1].copy()


def load_images(hands_dir: Path) -> list[list[PILImage.Image]]:
    images = []
    for hs_group in tqdm(sorted(os.listdir(hands_dir)), desc="Loading images"):
        grp_path = hands_dir / hs_group
        if not grp_path.is_dir():
            continue
        for hs in sorted(os.listdir(grp_path)):
            hs_path = grp_path / hs
            if not hs_path.is_dir():
                continue
            group = []
            for h in sorted(os.listdir(hs_path)):
                if not h.lower().endswith(".png"):
                    continue
                with open(hs_path / h, "rb") as img:
                    group.append(PILImage.open(img).copy())
            images.append(group)
    return images


def load_wilor_models(pretrained_dir: Path, device: torch.device):
    _install_chumpy_stub_if_needed()
    from wilor_mini.models.wilor import WiLor

    repo_id = "warmshao/WiLoR-mini"
    for fname in ["mano_mean_params.npz", "MANO_RIGHT.pkl", "wilor_final.ckpt", "detector.pt"]:
        target = pretrained_dir / "pretrained_models" / fname
        if not target.exists():
            hf_hub_download(
                repo_id=repo_id,
                subfolder="pretrained_models",
                filename=fname,
                local_dir=str(pretrained_dir),
            )

    detector = YOLO(str(pretrained_dir / "pretrained_models" / "detector.pt"))
    model = WiLor(
        mano_model_path=str(pretrained_dir / "pretrained_models" / "MANO_RIGHT.pkl"),
        mano_mean_path=str(pretrained_dir / "pretrained_models" / "mano_mean_params.npz"),
        focal_length=5000,
        image_size=256,
    )
    ckpt = torch.load(
        str(pretrained_dir / "pretrained_models" / "wilor_final.ckpt"),
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval().to(device)
    return detector, model


def pose_crop(
    images: list[list[PILImage.Image]],
    crop: float,
    detector: YOLO,
    model,
    device: torch.device,
    batch_size: int = 32,
    det_conf: float = 0.05,
    rescale_factor: float = 2.5,
) -> tuple[np.ndarray, int, int]:
    """Run end-to-end WiLoR (YOLO detector + WiLor 3D estimator) on one crop scale.

    Returns poses of shape (261, 6, 21, 3) in padded-canvas pixel coordinates
    matching mediapipe/main.py: (x_px, y_px) projected onto the im_size x im_size
    canvas and z_px scaled isotropically relative to the wrist (z_wrist = 0).
    """
    from wilor_mini.utils import utils

    n_hs = len(images)
    poses = np.zeros((n_hs, 6, 21, 3), dtype=np.float32)

    # Flatten all existing (hs_idx, ori_idx) images for batched inference
    flat_meta: list[tuple[int, int]] = []
    flat_bgrs: list[np.ndarray] = []
    for hi, hs in enumerate(images):
        for oi, img in enumerate(hs[:6]):
            flat_meta.append((hi, oi))
            flat_bgrs.append(pad_image_bgr(img, crop))

    detected = 0
    total = len(flat_bgrs)
    det_device = str(device)

    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch_bgrs = flat_bgrs[start : start + batch_size]
            batch_meta = flat_meta[start : start + batch_size]
            det_results = detector(batch_bgrs, conf=det_conf, verbose=False, device=det_device)

            patches = []
            valid_items = []
            for bgr, (hi, oi), res in zip(batch_bgrs, batch_meta, det_results):
                if len(res.boxes) == 0:
                    continue
                best_i = int(res.boxes.conf.argmax().item())
                bbox = res.boxes.xyxy[best_i].cpu().numpy()
                is_right = int(res.boxes.cls[best_i].item())
                center = (bbox[2:4] + bbox[0:2]) / 2.0
                scale = rescale_factor * (bbox[2:4] - bbox[0:2])
                bbox_size = float(scale.max())
                patch, _ = utils.generate_image_patch_cv2(
                    bgr,
                    center[0],
                    center[1],
                    bbox_size,
                    bbox_size,
                    256,
                    256,
                    is_right == 0,
                    1.0,
                    0,
                    border_mode=cv2.BORDER_CONSTANT,
                )
                patches.append(patch)
                valid_items.append((hi, oi, bgr.shape[1], bgr.shape[0], center, bbox_size, is_right))

            if not patches:
                continue

            x = torch.from_numpy(np.stack(patches)).to(device=device, dtype=torch.float32)
            out = model(x)
            kp3ds = out["pred_keypoints_3d"].cpu().numpy()
            pred_cams = out["pred_cam"].cpu().numpy()

            for k, (hi, oi, w_img, h_img, center, bbox_size, is_right) in enumerate(valid_items):
                kp3d = kp3ds[k].copy()
                pred_cam = pred_cams[k].copy()
                if is_right == 0:
                    kp3d[:, 0] = -kp3d[:, 0]
                    pred_cam[1] = -pred_cam[1]
                img_size = np.array([w_img, h_img], dtype=np.float32)
                f_scaled = 5000.0 / 256.0 * img_size.max()
                cam_t = utils.cam_crop_to_full(
                    pred_cam[None],
                    center[None],
                    np.array([bbox_size], dtype=np.float32),
                    img_size[None],
                    f_scaled,
                )[0]
                kp2d = utils.perspective_projection(
                    kp3d[None],
                    translation=cam_t[None],
                    focal_length=np.array([[f_scaled, f_scaled]], dtype=np.float32),
                    camera_center=img_size[None] / 2.0,
                )[0]
                z0 = float(kp3d[0, 2] + cam_t[2])
                px_per_m = f_scaled / max(z0, 1e-6)
                z_px = (kp3d[:, 2] - kp3d[0, 2]) * px_per_m
                poses[hi, oi] = np.concatenate([kp2d, z_px[:, None]], axis=-1)
                detected += 1

    return poses, detected, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WiLoR on 3D Hands Benchmark")
    parser.add_argument("--n-crops", type=int, default=16, help="Number of crop scales in [1, 3)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--det-conf", type=float, default=0.05)
    parser.add_argument("--pretrained-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("wilor_final.npy"))
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    hands_dir = here.parent.parent / "hands"
    pretrained_dir = args.pretrained_dir or (here / ".cache")
    pretrained_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Running WiLoR on {device} (n_crops={args.n_crops}, batch_size={args.batch_size})", flush=True)

    detector, model = load_wilor_models(pretrained_dir, device)
    images = load_images(hands_dir)
    assert len(images) == 261, f"Expected 261 hand shapes, got {len(images)}"

    crops = [1.0 + 2.0 * i / args.n_crops for i in range(args.n_crops)]
    all_poses = np.zeros((args.n_crops, len(images), 6, 21, 3), dtype=np.float32)

    t0 = time.monotonic()
    total_det = 0
    total_imgs = 0
    for ci, crop in enumerate(crops):
        c_poses, det_n, tot_n = pose_crop(
            images,
            crop,
            detector,
            model,
            device,
            batch_size=args.batch_size,
            det_conf=args.det_conf,
        )
        all_poses[ci] = c_poses
        total_det += det_n
        total_imgs += tot_n
        elapsed = time.monotonic() - t0
        eta = elapsed / (ci + 1) * (args.n_crops - ci - 1)
        print(
            f"  crop {ci + 1:2d}/{args.n_crops} (scale={crop:.3f}) | "
            f"det={det_n}/{tot_n} ({100.0 * det_n / tot_n:.1f}%) | "
            f"elapsed={elapsed:.0f}s ETA={eta:.0f}s",
            flush=True,
        )

    out_path = args.out if args.out.is_absolute() else (here / args.out)
    np.save(out_path, all_poses)
    print(
        f"Saved {out_path} {all_poses.shape} ({out_path.stat().st_size / 1e6:.2f} MB) | "
        f"overall detection={total_det}/{total_imgs} ({100.0 * total_det / total_imgs:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
