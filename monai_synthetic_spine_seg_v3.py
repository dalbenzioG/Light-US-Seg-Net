"""
CPU-friendly MONAI training pipeline that uses a synthetic 3D dataset.
Extended to include a Mobile U-Net (3D, lightweight, self-contained) option
and additional metrics / experiment utilities.

Usage example:
  python monai_synthetic_spine_seg_v2.py --arch MobileUNet --epochs 2 --samples 24 --val-samples 4

Requires: monai, torch, numpy
"""

import argparse
import json
import os
import random
from datetime import datetime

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
    RandGaussianNoised,
    RandFlipd,
    RandRotated,
    AsDiscrete,
)

from monai.metrics import DiceMetric
from monai.networks.nets import UNet, DynUNet, AttentionUnet
from monai.losses import DiceLoss
from monai.inferers import sliding_window_inference
from monai.utils import set_determinism
from monai.data import create_test_image_3d


def make_synthetic_pairs(n: int, image_size=(64, 64, 64), objects_range=(2, 5), seed: int = 42):
    """Create n (image, label) pairs using MONAI's built-in 3D generator.
    Labels are binary masks of random ellipsoids and blobs.
    """
    rng = np.random.default_rng(seed)
    data = []
    for i in range(n):
        num_objs = int(rng.integers(objects_range[0], objects_range[1] + 1))
        img, seg = create_test_image_3d(
            image_size[0], image_size[1], image_size[2],
            num_objs, rad_max=10, noise_max=0.05, num_seg_classes=1
        )
        img = img.astype(np.float32)[None, ...]  # (1, Z, Y, X)
        seg = seg.astype(np.uint8)[None, ...]    # (1, Z, Y, X)
        data.append({"image": img, "label": seg})

    return data


def build_datasets(train_n=24, val_n=4, seed=123):
    # Create synthetic arrays
    train_pairs = make_synthetic_pairs(train_n, seed=seed)
    val_pairs = make_synthetic_pairs(val_n, seed=seed + 1)

    # Transforms
    train_transforms = Compose([
        ScaleIntensityd(keys=["image"]),
        RandGaussianNoised(keys=["image"], prob=0.2, std=0.01),
        RandFlipd(keys=["image", "label"], prob=0.2, spatial_axis=0),
        RandRotated(keys=["image", "label"], prob=0.2,
                    range_x=0.1, range_y=0.1, range_z=0.1,
                    mode=("bilinear", "nearest")),
        EnsureTyped(keys=["image", "label"], device="cpu"),
    ])

    val_transforms = Compose([
        ScaleIntensityd(keys=["image"]),
        EnsureTyped(keys=["image", "label"]),
    ])


    # Wrap in MONAI Datasets
    train_ds = Dataset(data=train_pairs, transform=train_transforms)
    val_ds = Dataset(data=val_pairs, transform=val_transforms)
    return train_ds, val_ds


def build_loaders(train_ds, val_ds, batch_size=2, num_workers=0):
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
# Mobile U-Net 3D (tiny)
# -------------------------
# Implementation notes:
# - We implement separable (depthwise + pointwise) convs in 3D by using groups=channels
#   for the depthwise conv and a following 1x1x1 conv to mix channels (pointwise).
# - The model stays small (base_channels default=8) to keep CPU-friendly.
# - Architecture: encoder blocks (separable convs + downsample), bottleneck, decoder with transpose conv upsamples.
class SeparableConv3d(nn.Module):
    """Depthwise separable conv in 3D: depthwise (groups=in_channels) + pointwise (1x1x1)."""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        # Depthwise conv: groups = in_ch (each channel separately)
        self.depthwise = nn.Conv3d(in_ch, in_ch, kernel_size=kernel_size, stride=stride,
                                   padding=padding, groups=in_ch, bias=bias)
        self.pointwise = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=bias)
        self.bn = nn.BatchNorm3d(out_ch)
        self.act = nn.PReLU(out_ch)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class MobileUNet3D(nn.Module):
    def __init__(self, spatial_dims=3, in_channels=1, out_channels=1, base_channels=8, depth=3):
        """
        A compact Mobile U-Net adapted to 3D.
        base_channels: number of filters in the first stage (small to keep CPU-friendly)
        depth: number of downsampling steps
        """
        super().__init__()
        assert spatial_dims == 3, "This MobileUNet3D implementation expects spatial_dims=3"
        self.depth = depth

        # Encoder
        enc_channels = [base_channels * (2 ** i) for i in range(depth + 1)]  # include bottleneck level
        self.enc_blocks = nn.ModuleList()
        for i, out_ch in enumerate(enc_channels):
            in_ch = in_channels if i == 0 else enc_channels[i - 1]
            # two separable convs per block (lightweight)
            block = nn.Sequential(
                SeparableConv3d(in_ch, out_ch, kernel_size=3, padding=1),
                SeparableConv3d(out_ch, out_ch, kernel_size=3, padding=1),
            )
            self.enc_blocks.append(block)

        # Downsample layers (maxpool-like via stride=2 separable conv in depthwise)
        self.downs = nn.ModuleList()
        for i in range(depth):
            # use depthwise separable conv with stride=2 to downsample
            ch = enc_channels[i]
            down = SeparableConv3d(ch, ch, kernel_size=3, stride=2, padding=1)
            self.downs.append(down)

        # Bottleneck (already included as enc_blocks[-1])
        # Decoder
        self.up_convs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            in_ch = enc_channels[i + 1]
            out_ch = enc_channels[i]
            # upsample via ConvTranspose3d (light) then conv blocks (separable)
            up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
            self.up_convs.append(up)
            block = nn.Sequential(
                SeparableConv3d(in_ch, out_ch, kernel_size=3, padding=1),
                SeparableConv3d(out_ch, out_ch, kernel_size=3, padding=1),
            )
            self.dec_blocks.append(block)

        # Final 1x1 conv to get desired out_channels
        self.final_conv = nn.Conv3d(enc_channels[0], out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder forward with skip connections
        skips = []
        out = x
        for i in range(len(self.enc_blocks)):
            out = self.enc_blocks[i](out)
            skips.append(out)
            if i < self.depth:
                out = self.downs[i](out)

        # out now at bottleneck (skips[-1] is bottleneck)
        # Decoder
        for i in range(self.depth):
            idx = i  # up index (0 is first up from bottleneck)
            out = self.up_convs[idx](out)
            # corresponding skip: skips[len(skips) - 2 - i], because skips includes bottleneck
            skip = skips[-2 - i]
            # If shapes mismatch due to rounding, center-crop skip to out size (robust)
            if skip.shape[2:] != out.shape[2:]:
                # compute crop slices
                crop_slices = []
                for s_skip, s_out in zip(skip.shape[2:], out.shape[2:]):
                    start = (s_skip - s_out) // 2
                    end = start + s_out
                    crop_slices.append(slice(start, end))
                skip = skip[:, :, crop_slices[0], crop_slices[1], crop_slices[2]]
            out = torch.cat([out, skip], dim=1)  # concat channels
            out = self.dec_blocks[idx](out)

        out = self.final_conv(out)
        return out


def build_model(arch_name, spatial_dims=3, in_channels=1, out_channels=1):
    if arch_name == "UNet":
        # Very small UNet for CPU training
        model = UNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=(8, 16, 32),
            strides=(2, 2),
            num_res_units=1,
            act="PRELU",
            norm="BATCH",
        )
    elif arch_name == "DynUNet":
        # Very small DynUNet for CPU training
        strides = [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]]
        kernels = [[3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]]
        model = DynUNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernels,
            strides=strides,
            upsample_kernel_size=[k for k in strides[1:]],
            act_name="PRELU",
            norm_name="BATCH",
            deep_supervision=False,
        )
    elif arch_name == "AttentionUnet":
        # Very small AttentionUNet for CPU training
        model = AttentionUnet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=(8, 16, 32, 64, 128),
            strides=(2, 2, 2, 2),
        )
    elif arch_name == "MobileUNet":
        # Our lightweight 3D Mobile U-Net implementation (self-contained)
        model = MobileUNet3D(spatial_dims=spatial_dims, in_channels=in_channels, out_channels=out_channels,
                             base_channels=8, depth=3)
    else:
        raise ValueError(f"Unknown architecture: {arch_name}. Choose: UNet, DynUNet, AttentionUnet, MobileUNet")
    # Display model statistics (important for memory constraints)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Architecture: {arch_name}, Parameters: {total_params:,}")

    return model


def compute_basic_binary_metrics(preds, labels, eps=1e-6):
    """
    preds, labels: binary tensors of same shape (B, C, Z, Y, X) or (B, Z, Y, X) if C=1 removed.
    Returns scalar precision, recall (sensitivity), dice.
    """
    # ensure shapes: collapse channel dim if present (assume single channel segmentation)
    if preds.dim() == 5 and preds.shape[1] == 1:
        preds = preds[:, 0]
    if labels.dim() == 5 and labels.shape[1] == 1:
        labels = labels[:, 0]

    preds = preds.float()
    labels = labels.float()

    tp = (preds * labels).sum()
    fp = (preds * (1 - labels)).sum()
    fn = ((1 - preds) * labels).sum()

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    return precision.item(), recall.item(), dice.item()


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


def validate(model, loader, device, roi_size=(64, 64, 64), sw_batch_size=1):
    model.eval()
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    post_pred = Compose([AsDiscrete(threshold=0.5)])
    post_label = Compose([AsDiscrete(threshold=0.5)])
    precisions = []
    recalls = []
    dices = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            preds = sliding_window_inference(images, roi_size, sw_batch_size, model)
            # MONAI DiceMetric expects tensors; use it for reporting consistency
            dice_metric(y_pred=post_pred(preds), y=post_label(labels))
            # compute basic precision/recall/dice per-batch via thresholding
            bin_preds = post_pred(preds)
            bin_labels = post_label(labels)
            p, r, d = compute_basic_binary_metrics(bin_preds, bin_labels)
            precisions.append(p)
            recalls.append(r)
            dices.append(d)
    mean_dice = dice_metric.aggregate().item()
    dice_metric.reset()
    mean_precision = float(np.mean(precisions)) if len(precisions) > 0 else 0.0
    mean_recall = float(np.mean(recalls)) if len(recalls) > 0 else 0.0
    mean_dices_simple = float(np.mean(dices)) if len(dices) > 0 else 0.0
    return {
        "monai_dice": mean_dice,
        "precision": mean_precision,
        "recall": mean_recall,
        "simple_dice": mean_dices_simple,
    }


def main():
    parser = argparse.ArgumentParser(description="CPU-friendly MONAI training pipeline with synthetic data.")
    
    # Define arguments for the script
    parser.add_argument("--arch", type=str, default="UNet", choices=["UNet", "DynUNet", "AttentionUnet", "MobileUNet"],
                        help="Neural network architecture to use.")
    parser.add_argument("--epochs", type=int, default=2,
                        help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Batch size for training.")
    parser.add_argument("--samples", type=int, default=24,
                        help="Number of synthetic training samples.")
    parser.add_argument("--val-samples", type=int, default=4,
                        help="Number of synthetic validation samples.")
    parser.add_argument("--seed", type=int, default=2025,
                        help="Random seed for reproducibility.")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate.")
    parser.add_argument("--artifact-dir", type=str, default="artifacts",
                        help="Directory to save artifacts.")
    parser.add_argument("--save-each-epoch", action="store_true",
                        help="If set, save a checkpoint at every epoch (epoch_{:02d}.pth).")
    args = parser.parse_args()

    os.makedirs(args.artifact_dir, exist_ok=True)

    # Determinism for reproducibility
    set_determinism(seed=args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cpu")  # force CPU

    print("MONAI / Torch config:")
    print_config()

    train_ds, val_ds = build_datasets(train_n=args.samples, val_n=args.val_samples, seed=args.seed)
    train_loader, val_loader = build_loaders(train_ds, val_ds, batch_size=args.batch_size)

    model = build_model(args.arch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = DiceLoss(sigmoid=True)

    best_dice = -1.0
    best_path = os.path.join(args.artifact_dir, "best_model.pth")

    # For tracking metrics over epochs
    metrics_history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics = validate(model, val_loader, device)
        val_dice = val_metrics["monai_dice"]
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_monai_dice={val_dice:.4f} | "
              f"precision={val_metrics['precision']:.4f} | recall={val_metrics['recall']:.4f} | "
              f"simple_dice={val_metrics['simple_dice']:.4f}")

        # Save epoch checkpoint if requested
        epoch_ckpt_path = os.path.join(args.artifact_dir, f"epoch_{epoch:02d}.pth")
        if args.save_each_epoch:
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_metrics": val_metrics,
                "arch": args.arch
            }, epoch_ckpt_path)
            print(f"Saved epoch checkpoint to {epoch_ckpt_path}")

        # Save best
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_metrics": val_metrics,
                "arch": args.arch
            }, best_path)
            print(f"Saved new best model to {best_path}")

        # record history
        metrics_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_metrics": val_metrics,
        })

    # Save run config and metrics history
    run_cfg = {
        "timestamp": datetime.now().isoformat(),
        "architecture": args.arch,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "samples": args.samples,
        "val_samples": args.val_samples,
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

    print("\nDone. Send the 'artifacts' folder to your advisor to continue training on GPU.")


if __name__ == "__main__":
    main()