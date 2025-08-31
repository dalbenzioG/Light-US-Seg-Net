# Attention U-Net (2D), with validation panels and W&B
python monai_ultrasound_synth_v3.py \
  --spatial-dims 2 --arch AttentionUnet2D \
  --epochs 5 --samples 40 --val-samples 8 \
  --image-size 256 --viz-every 1 --viz-samples 3 \
  --wandb --wandb-project spine-ultrasound --wandb-run-name attn-2d

# Mobile U-Net (2D), extra light on CPU
python monai_ultrasound_synth_v3.py \
  --spatial-dims 2 --arch MobileUNet2D \
  --epochs 5 --samples 40 --val-samples 8 \
  --image-size 256 --viz-every 1 --viz-samples 3 \
  --wandb --wandb-project spine-ultrasound --wandb-run-name mobile-2d
