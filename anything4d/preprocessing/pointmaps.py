"""Per-frame pointmaps and cameras: VGGT-Omega over the whole clip (default) or MoGe per frame."""
import os
from pathlib import Path
import tempfile

import numpy as np
from anything4d.runtime import empty_cache, inference_autocast, resolve_device

OMEGA_REPO, OMEGA_CKPT = "facebook/VGGT-Omega", "vggt_omega_1b_512.pt"


def vggt_omega_pointmaps(frames, res=512, *, device="auto", checkpoint=None):
    """VGGT-Omega on the full frames: per-frame camera-space pointmaps (pytorch3d convention), normalized K, and the scene."""
    import torch
    from huggingface_hub import hf_hub_download
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    dev = resolve_device(device)
    w0, h0 = frames[0].size
    assert 0.5 <= h0 / w0 <= 2.0, f"aspect {h0 / w0:.2f} would be center-cropped by the VGGT-Omega loader"
    local_ckpt = Path("checkpoints") / "vggt_omega" / OMEGA_CKPT
    if checkpoint is None:
        checkpoint = local_ckpt if local_ckpt.is_file() else hf_hub_download(OMEGA_REPO, OMEGA_CKPT)
    model = VGGTOmega(autocast=dev.type == "cuda").eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    model.to(dev)
    with tempfile.TemporaryDirectory(prefix="a4d_omega_") as tmp:
        paths = []
        for t, im in enumerate(frames):
            image_path = os.path.join(tmp, f"{t:04d}.jpg")
            im.save(image_path, quality=95)
            paths.append(image_path)
        images = load_and_preprocess_images(paths, image_resolution=res).to(dev)
    with torch.inference_mode():
        if dev.type == "mps":
            # The upstream camera and depth heads use float32. Keep that contract
            # while applying MPS autocast to the large shared transformer.
            with inference_autocast(dev, torch.bfloat16):
                tokens, patch_start = model.aggregator(images.unsqueeze(0))
            tokens = [token.float() if token is not None else None for token in tokens]
            pred = {
                "pose_enc": model.camera_head(tokens, patch_token_start=patch_start),
                "images": images.unsqueeze(0),
            }
            pred["depth"], pred["depth_conf"] = model.dense_head(
                tokens, images=pred["images"], patch_token_start=patch_start)
            del tokens
        else:
            pred = model(images)
    extr, intr = encoding_to_camera(pred["pose_enc"], pred["images"].shape[-2:])
    extr, intr = extr[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()
    conf = pred["depth_conf"][0].float().cpu().numpy().reshape(depth.shape)
    colors = images.permute(0, 2, 3, 1).float().cpu().numpy()
    del model, pred, images
    empty_cache(dev)
    S, H, W = depth.shape
    u = np.tile(np.arange(W, dtype=np.float32)[None, :], (H, 1)); v = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    pms, Kn, c2w, world = [], [], [], []
    for s in range(S):
        K, D = intr[s], depth[s]
        X = (u - K[0, 2]) / K[0, 0] * D; Y = (v - K[1, 2]) / K[1, 1] * D
        pms.append(np.stack([-X, -Y, D], 0))
        Kn.append(np.array([[K[0, 0] / W, 0, K[0, 2] / W], [0, K[1, 1] / H, K[1, 2] / H], [0, 0, 1]], np.float32))
        E = np.eye(4, dtype=np.float32); E[:3] = extr[s]; Ci = np.linalg.inv(E); c2w.append(Ci)
        world.append(np.stack([X, Y, D], -1) @ Ci[:3, :3].T + Ci[:3, 3])
    pms = np.stack(pms).astype(np.float16).astype(np.float32)
    scene = {"pointmaps": pms, "intrinsics": np.stack(Kn), "intrinsics_px": intr.astype(np.float32), "cam_c2w": np.stack(c2w),
             "world_points": np.stack(world).astype(np.float32), "depth": depth.astype(np.float32), "conf": conf.astype(np.float32),
             "colors": colors.astype(np.float16), "proc_hw": np.array([H, W])}
    return list(pms), list(scene["intrinsics"]), scene


def _alias_utils3d_pt():
    """MoGe v1 calls utils3d.pt; newer utils3d only exposes utils3d.torch."""
    import importlib
    import sys
    import utils3d
    if "pt" not in vars(utils3d):
        sys.modules.setdefault("utils3d.pt", importlib.import_module("utils3d.torch"))
        utils3d.pt = sys.modules["utils3d.pt"]


def moge_pointmaps(workspace, imgs, msks, *, device="auto"):
    """Per-frame MoGe pointmaps through the released SAM 3D Objects pipeline (no camera motion: identity poses)."""
    from anything4d.external.sam3d import configure_sam3d
    from hydra.utils import instantiate
    dev = resolve_device(device)
    configure_sam3d(dev)
    _alias_utils3d_pt()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(workspace, "pipeline.yaml"))
    cfg.workspace_dir, cfg.compile_model = workspace, False
    cfg.device = str(dev)
    if dev.type != "cuda":
        cfg.depth_model.device = str(dev)
        cfg.slat_decoder_mesh_config_path = None
        cfg.slat_decoder_mesh_ckpt_path = None
    released = instantiate(cfg)
    pms, Ks = [], []
    for im, mk in zip(imgs, msks):
        rgba = np.asarray(released.merge_image_and_mask(np.asarray(im), mk.astype(np.uint8) * 255), dtype=np.uint8)
        d = released.compute_pointmap(rgba, pointmap=None)
        pms.append(d["pointmap"].detach().float().cpu().numpy())
        Ks.append(d["intrinsics"].detach().float().cpu().numpy().reshape(3, 3))
    del released
    empty_cache(dev)
    return pms, Ks
