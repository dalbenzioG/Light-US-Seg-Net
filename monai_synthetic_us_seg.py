"""
CPU-friendly MONAI training pipeline with synthetic ULTRASOUND-LIKE data.
- Adds a 2D-first setup (default) that better mimics B-mode ultrasound
- Optional 3D mode kept for parity/testing
- Validation-time visualization panels saved to disk (and optionally to Weights & Biases)
- Minimal, self-contained speckle + depth attenuation + shadow artifacts

Example:
  python monai_ultrasound_synth_v3.py \
    --spatial-dims 2 --arch UNet --epochs 5 --samples 40 --val-samples 8 \
    --image-size 256 --viz-samples 3 --viz-every 1 --save-each-epoch \
    --wandb --wandb-project spine-ultrasound --wandb-run-name cpu-smoketest

Requirements: monai, torch, numpy, matplotlib (for PNG panels), (optional) wandb
"""

import argparse
import json
import os
import random
from datetime import datetime
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from monai.config import print_config
from monai.data import Dataset, list_data_collate
from monai.transforms import (
    Compose,
    EnsureTyped,
    ScaleIntensityd,
    RandGaussianSmoothd,
    RandFlipd,
    RandRotated,
    RandHistogramShiftd,
    RandAdjustContrastd,
    AsDiscrete,
)
from monai.metrics import DiceMetric
from monai.networks.nets import UNet, AttentionUnet
from monai.losses import DiceLoss
from monai.inferers import sliding_window_inference
from monai.utils import set_determinism
from monai.data import create_test_image_2d, create_test_image_3d

# -------------------------
# Ultrasound-like helpers (NumPy-based, CPU cheap)
# -------------------------

def _rayleigh_speckle(shape: Tuple[int, ...], scale: float) -> np.ndarray:
    # Rayleigh distribution for multiplicative speckle
    return np.random.rayleigh(scale=scale, size=shape).astype(np.float32)


def simulate_ultrasound_like(img: np.ndarray, depth_axis: int = 0,
                              speckle_scale: Tuple[float, float] = (0.3, 0.6),
                              depth_alpha: Tuple[float, float] = (0.002, 0.01),
                              shadow_prob: float = 0.6,
                              seed: int = None) -> np.ndarray:
    """
    img: 2D numpy array in [0, 1]. Returns ultrasound-like image in [0,1].
    - multiplicative Rayleigh speckle
    - depth attenuation (TGC-like inverse ramp)
    - random vertical shadow cones
    Keep it simple & fast for CPU.
    """
    rng = np.random.default_rng(seed)
    x = img.astype(np.float32)
    x = np.clip(x, 0.0, 1.0)

    # (1) multiplicative speckle
    s = rng.uniform(*speckle_scale)
    speckle = _rayleigh_speckle(x.shape, s)
    x = x * speckle

    # (2) depth attenuation: exponential fall-off along depth axis
    H, W = x.shape
    if depth_axis == 0:
        t = np.linspace(0.0, 1.0, H, dtype=np.float32).reshape(H, 1)
    else:
        t = np.linspace(0.0, 1.0, W, dtype=np.float32).reshape(1, W)
    alpha = rng.uniform(*depth_alpha)
    atten = np.exp(-alpha * (t * 100.0)).astype(np.float32)  # scale for visible effect
    x = x * atten

    # (3) shadow(s): choose 1-3 columns/regions; attenuate below a random row
    if rng.random() < shadow_prob:
        num_shadows = rng.integers(1, 4)
        for _ in range(num_shadows):
            cx = int(rng.integers(0, W))
            start_r = int(rng.integers(int(0.2 * H), int(0.6 * H)))
            strength = rng.uniform(0.5, 0.9)  # how strong the shadow is
            width = int(rng.integers(max(3, W // 32), max(6, W // 12)))
            left = max(0, cx - width)
            right = min(W, cx + width)
            # attenuate rows >= start_r in [left:right]
            decay = np.linspace(1.0, 1.0 - strength, H - start_r, dtype=np.float32).reshape(-1, 1)
            x[start_r:, left:right] *= decay

    # normalize to [0,1]
    x = x - x.min()
    m = x.max()
    if m > 1e-6:
        x = x / m
    return x


# -------------------------
# Data creation
# -------------------------

def make_synthetic_ultrasound_pairs_2d(n: int, image_size: int = 256,
                                        objects_range: Tuple[int, int] = (2, 5),
                                        seed: int = 42) -> List[dict]:
    """Create n (image, label) pairs using MONAI's 2D generator + ultrasound-like effects."""
    rng = np.random.default_rng(seed)
    data = []
    for i in range(n):
        num_objs = int(rng.integers(objects_range[0], objects_range[1] + 1))
        img, seg = create_test_image_2d(image_size, image_size, num_objs,
                                        rad_max=int(0.12 * image_size), noise_max=0.0, num_seg_classes=1)
        # Base to [0,1]
        img = img.astype(np.float32)
        img = img - img.min()
        if img.max() > 1e-6:
            img = img / img.max()
        # Ultrasound-like simulation
        img = simulate_ultrasound_like(img, depth_axis=0, seed=seed + i)
        # Light log compression (emulates B-mode log amp)
        img = np.log1p(3.0 * img).astype(np.float32)
        img = img - img.min()
        if img.max() > 1e-6:
            img = img / img.max()
        # shape to (1, H, W)
        img = img[None, ...].astype(np.float32)
        seg = seg.astype(np.uint8)[None, ...]
        data.append({"image": img, "label": seg})
    return data


def make_synthetic_pairs_3d(n: int, image_size=(64, 64, 64), objects_range=(2, 5), seed: int = 42):
    rng = np.random.default_rng(seed)
    data = []
    for i in range(n):
        num_objs = int(rng.integers(objects_range[0], objects_range[1] + 1))
        img, seg = create_test_image_3d(image_size[0], image_size[1], image_size[2],
                                        num_objs, rad_max=10, noise_max=0.0, num_seg_classes=1)
        # normalize and add mild speckle slice-wise for 3D (fast approximation)
        img = img.astype(np.float32)
        img = img - img.min()
        if img.max() > 1e-6:
            img = img / img.max()
        # slice-wise US effect on axial slices
        for z in range(img.shape[0]):
            img[z] = simulate_ultrasound_like(img[z], depth_axis=0, seed=seed + i + z)
        img = img[None, ...].astype(np.float32)   # (1, Z, Y, X)
        seg = seg.astype(np.uint8)[None, ...]
        data.append({"image": img, "label": seg})
    return data


def build_datasets(spatial_dims=2, train_n=40, val_n=8, image_size=256, seed=123):
    if spatial_dims == 2:
        train_pairs = make_synthetic_ultrasound_pairs_2d(train_n, image_size=image_size, seed=seed)
        val_pairs = make_synthetic_ultrasound_pairs_2d(val_n, image_size=image_size, seed=seed + 1)
        train_transforms = Compose([
            ScaleIntensityd(keys=["image"]),
            # Anisotropic blur (axial heavier): for 2D, sigma=(axial, lateral)
            RandGaussianSmoothd(keys=["image"], sigma_x=(1.0, 2.5), sigma_y=(0.3, 0.8), prob=0.3),
            RandFlipd(keys=["image", "label"], prob=0.2, spatial_axis=1),  # left-right flip
            RandHistogramShiftd(keys=["image"], num_control_points=(4, 7), prob=0.3),
            RandAdjustContrastd(keys=["image"], prob=0.2, gamma=(0.7, 1.3)),
            EnsureTyped(keys=["image", "label"], device="cpu"),
        ])
        val_transforms = Compose([
            ScaleIntensityd(keys=["image"]),
            EnsureTyped(keys=["image", "label"], device="cpu"),
        ])
    else:  # 3D fallback
        train_pairs = make_synthetic_pairs_3d(train_n, seed=seed)
        val_pairs = make_synthetic_pairs_3d(val_n, seed=seed + 1)
        train_transforms = Compose([
            ScaleIntensityd(keys=["image"]),
            RandFlipd(keys=["image", "label"], prob=0.2, spatial_axis=0),
            RandRotated(keys=["image", "label"], prob=0.2, range_x=0.1, range_y=0.1, range_z=0.1,
                        mode=("bilinear", "nearest")),
            EnsureTyped(keys=["image", "label"], device="cpu"),
        ])
        val_transforms = Compose([
            ScaleIntensityd(keys=["image"]),
            EnsureTyped(keys=["image", "label"], device="cpu"),
        ])

    train_ds = Dataset(data=train_pairs, transform=train_transforms)
    val_ds = Dataset(data=val_pairs, transform=val_transforms)
    return train_ds, val_ds


def build_loaders(train_ds, val_ds, batch_size=8, num_workers=0):
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=list_data_collate,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=list_data_collate,
        pin_memory=False,
    )
    return train_loader, val_loader


# -------------------------
# Models (2D by default; keep 3D option)
# -------------------------

class SeparableConv2d(nn.Module):
    """Depthwise separable conv in 2D: depthwise (groups=in_channels) + pointwise (1x1)."""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, stride=stride,
                                   padding=padding, groups=in_ch, bias=bias)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)
        self.bn = nn.InstanceNorm2d(out_ch, affine=True)
        self.act = nn.PReLU(out_ch)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class MobileUNet2D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=8, depth=4):
        super().__init__()
        self.depth = depth
        enc_channels = [base_channels * (2 ** i) for i in range(depth)]
        bottleneck_ch = base_channels * (2 ** depth)

        # Encoder blocks
        self.enc_blocks = nn.ModuleList()
        ch_in = in_channels
        for ch_out in enc_channels:
            block = nn.Sequential(
                SeparableConv2d(ch_in, ch_out, 3, 1, 1),
                SeparableConv2d(ch_out, ch_out, 3, 1, 1),
            )
            self.enc_blocks.append(block)
            ch_in = ch_out

        # Downsamplers (stride-2 separable conv)
        self.downs = nn.ModuleList([
            SeparableConv2d(c, c, 3, 2, 1) for c in enc_channels
        ])

        # Bottleneck
        self.bottleneck = nn.Sequential(
            SeparableConv2d(enc_channels[-1], bottleneck_ch, 3, 1, 1),
            SeparableConv2d(bottleneck_ch, bottleneck_ch, 3, 1, 1),
        )

        # Decoder
        self.up_convs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        ch = bottleneck_ch
        for skip_ch in reversed(enc_channels):
            self.up_convs.append(nn.ConvTranspose2d(ch, skip_ch, kernel_size=2, stride=2))
            self.dec_blocks.append(nn.Sequential(
                SeparableConv2d(skip_ch + skip_ch, skip_ch, 3, 1, 1),
                SeparableConv2d(skip_ch, skip_ch, 3, 1, 1),
            ))
            ch = skip_ch

        self.final_conv = nn.Conv2d(enc_channels[0], out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        out = x
        for i, blk in enumerate(self.enc_blocks):
            out = blk(out)
            skips.append(out)
            out = self.downs[i](out)
        out = self.bottleneck(out)
        for i, up in enumerate(self.up_convs):
            out = up(out)
            skip = skips[-(i + 1)]
            # center-crop skip if shape mismatch
            if skip.shape[-2:] != out.shape[-2:]:
                sy, sx = skip.shape[-2:]
                oy, ox = out.shape[-2:]
                by = (sy - oy) // 2; bx = (sx - ox) // 2
                skip = skip[..., by:by+oy, bx:bx+ox]
            out = torch.cat([out, skip], dim=1)
            out = self.dec_blocks[i](out)
        return self.final_conv(out)


def build_model(arch_name: str, spatial_dims=2, in_channels=1, out_channels=1):
    arch_name = arch_name.strip()
    two_d_only = {"AttentionUnet2D", "MobileUNet2D"}
    if arch_name in two_d_only and spatial_dims != 2:
        raise ValueError(f"{arch_name} is 2D-only. Use --spatial-dims 2.")

    if arch_name == "UNet":
        model = UNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=(8, 16, 32, 64) if spatial_dims == 2 else (8, 16, 32),
            strides=(2, 2, 2) if spatial_dims == 2 else (2, 2),
            num_res_units=1,
            act="PRELU",
            norm="INSTANCE",
        )
    elif arch_name == "AttentionUnet2D":
        model = AttentionUnet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=(8, 16, 32, 64),
            strides=(2, 2, 2, 2),
        )
    elif arch_name == "MobileUNet2D":
        model = MobileUNet2D(in_channels=in_channels, out_channels=out_channels,
                              base_channels=8, depth=4)
    else:
        raise ValueError("Unknown architecture: %s. Choose: UNet, AttentionUnet2D, MobileUNet2D" % arch_name)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Architecture: {arch_name}, spatial_dims={spatial_dims}, Parameters: {total_params:,}")
    return model

# -------------------------
# Training / Validation
# -------------------------

def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    epoch_loss = 0.0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / max(1, len(loader))


def _forward_eval(model, images, spatial_dims):
    if spatial_dims == 2:
        return model(images)  # no SWI needed for small 2D
    else:
        roi_size = tuple(int(s) for s in images.shape[-3:])
        return sliding_window_inference(images, roi_size, 1, model)


def validate(model, loader, device, include_background=False, spatial_dims=2):
    model.eval()
    dice_metric = DiceMetric(include_background=include_background, reduction="mean")
    post = Compose([AsDiscrete(threshold=0.5)])

    preds_cache = []  # keep few for visualization
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            logits = _forward_eval(model, images, spatial_dims)
            preds = post(logits)
            dice_metric(y_pred=preds, y=labels)
            # cache first item for visualization
            preds_cache.append((images.cpu(), labels.cpu(), preds.cpu()))
    mean_dice = dice_metric.aggregate().item()
    dice_metric.reset()
    return mean_dice, preds_cache


# -------------------------
# Visualization (PNG panels) + Optional W&B
# -------------------------

def save_val_panels(preds_cache, out_dir, epoch, max_samples=3, spatial_dims=2):
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    k = min(max_samples, len(preds_cache))
    saved_paths = []
    for i in range(k):
        img_t, lab_t, pred_t = preds_cache[i]
        # take first item of batch, squeeze channel
        img = img_t[0, 0].numpy()
        lab = lab_t[0, 0].numpy()
        prd = pred_t[0, 0].numpy()

        fig = plt.figure(figsize=(10, 3.2))
        ax1 = plt.subplot(1, 3, 1)
        ax1.imshow(img, cmap="gray"); ax1.set_title("Image"); ax1.axis("off")
        ax2 = plt.subplot(1, 3, 2)
        ax2.imshow(img, cmap="gray"); ax2.imshow(lab, alpha=0.35); ax2.set_title("Label"); ax2.axis("off")
        ax3 = plt.subplot(1, 3, 3)
        ax3.imshow(img, cmap="gray"); ax3.imshow(prd, alpha=0.35); ax3.set_title("Prediction"); ax3.axis("off")
        p = os.path.join(out_dir, f"epoch_{epoch:02d}_sample_{i:02d}.png")
        plt.tight_layout()
        fig.savefig(p, dpi=120)
        plt.close(fig)
        saved_paths.append(p)
    return saved_paths


def main():
    parser = argparse.ArgumentParser(description="CPU-friendly MONAI with ultrasound-like synthetic data + viz + W&B")

    parser.add_argument("--spatial-dims", type=int, default=2, choices=[2, 3], help="Use 2D (default) or 3D")
    parser.add_argument("--arch", type=str, default="UNet", choices=["UNet", "AttentionUnet2D", "MobileUNet2D"], help="Backbone architecture")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--val-samples", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256, help="2D size (square)")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--artifact-dir", type=str, default="artifacts")
    parser.add_argument("--save-each-epoch", action="store_true")

    # Visualization
    parser.add_argument("--viz-every", type=int, default=1, help="Save validation panels every N epochs")
    parser.add_argument("--viz-samples", type=int, default=3, help="How many validation samples to visualize")

    # W&B
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging if installed")
    parser.add_argument("--wandb-project", type=str, default="ultrasound-sandbox")
    parser.add_argument("--wandb-run-name", type=str, default=None)

    args = parser.parse_args()

    os.makedirs(args.artifact_dir, exist_ok=True)

    # Determinism
    set_determinism(seed=args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    device = torch.device("cpu")  # force CPU

    print("MONAI / Torch config:")
    print_config()

    # Data
    train_ds, val_ds = build_datasets(spatial_dims=args.spatial_dims,
                                      train_n=args.samples, val_n=args.val_samples,
                                      image_size=args.image_size, seed=args.seed)
    train_loader, val_loader = build_loaders(train_ds, val_ds, batch_size=args.batch_size)

    # Model & optim
    model = build_model(args.arch, spatial_dims=args.spatial_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = DiceLoss(sigmoid=True)

    # W&B setup (optional)
    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb_run = wandb.init(project=args.wandb_project, name=args.wandb_run_name,
                                   config={
                                       "spatial_dims": args.spatial_dims,
                                       "arch": args.arch,
                                       "epochs": args.epochs,
                                       "batch_size": args.batch_size,
                                       "samples": args.samples,
                                       "val_samples": args.val_samples,
                                       "image_size": args.image_size,
                                       "seed": args.seed,
                                       "lr": args.lr,
                                   })
        except Exception as e:
            print(f"[W&B] Skipping W&B logging (import/init failed): {e}")

    best_dice = -1.0
    best_path = os.path.join(args.artifact_dir, "best_model.pth")

    metrics_history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_dice, preds_cache = validate(model, val_loader, device,
                                         include_background=False, spatial_dims=args.spatial_dims)
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_dice={val_dice:.4f}")

        # Save per-epoch checkpoint if requested
        if args.save_each_epoch:
            ep_path = os.path.join(args.artifact_dir, f"epoch_{epoch:02d}.pth")
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_dice": val_dice,
                "arch": args.arch,
            }, ep_path)
            print(f"Saved epoch checkpoint to {ep_path}")

        # Save best
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_dice": val_dice,
                "arch": args.arch,
            }, best_path)
            print(f"Saved new best model to {best_path}")

        # Visualization panels
        panel_paths = []
        if (epoch % args.viz_every) == 0:
            vis_dir = os.path.join(args.artifact_dir, "val_vis")
            panel_paths = save_val_panels(preds_cache, vis_dir, epoch, max_samples=args.viz_samples,
                                          spatial_dims=args.spatial_dims)

        # W&B logging
        if wandb_run is not None:
            import wandb
            log_dict = {"train/loss": train_loss, "val/dice": val_dice, "epoch": epoch}
            # Log a few panels
            images = []
            for p in panel_paths:
                try:
                    images.append(wandb.Image(p))
                except Exception:
                    pass
            if images:
                log_dict["val/panels"] = images
            wandb.log(log_dict)

        metrics_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_dice": float(val_dice),
        })

    # Save run config + history
    run_cfg = {
        "timestamp": datetime.now().isoformat(),
        "architecture": args.arch,
        "spatial_dims": args.spatial_dims,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "samples": args.samples,
        "val_samples": args.val_samples,
        "image_size": args.image_size,
        "seed": args.seed,
        "lr": args.lr,
        "artifact_dir": args.artifact_dir,
        "torch_version": torch.__version__,
    }
    with open(os.path.join(args.artifact_dir, "run_config.json"), "w") as f:
        json.dump(run_cfg, f, indent=2)
    with open(os.path.join(args.artifact_dir, "metrics_history.json"), "w") as f:
        json.dump(metrics_history, f, indent=2)

    print(f"Wrote config to {os.path.join(args.artifact_dir, 'run_config.json')}")
    print(f"Wrote metrics history to {os.path.join(args.artifact_dir, 'metrics_history.json')}")
    print("Done. Send the 'artifacts' folder to your advisor or continue on GPU.")


if __name__ == "__main__":
    main()
