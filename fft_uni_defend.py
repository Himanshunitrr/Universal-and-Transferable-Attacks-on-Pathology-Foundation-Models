#!/usr/bin/env python3
"""
Evaluate 2D FFT circular low-pass filtering defense on UNI2-h:
  - Reports Clean, Clean+FFT (clean accuracy tax), Attacked, and Attacked+FFT
  - Caches the FFT circular mask on GPU instead of recomputing every batch
"""

import argparse
import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from train_utap_uni import get_model
from uni_benchmark import LabeledHistologyDataset


def create_circular_mask(h, w, radius, device):
    cy, cx = h // 2, w // 2
    y, x = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    dist = torch.sqrt((x.float() - cx) ** 2 + (y.float() - cy) ** 2)
    return (dist <= radius).float().unsqueeze(0).unsqueeze(0)


def apply_fft_filter_batch(image_batch, mask_batch):
    f_shift = torch.fft.fftshift(torch.fft.fft2(image_batch), dim=(-2, -1))
    img_filt = torch.fft.ifft2(torch.fft.ifftshift(f_shift * mask_batch, dim=(-2, -1)))
    return torch.clamp(torch.real(img_filt), 0.0, 1.0)


@torch.no_grad()
def evaluate(model, clf, loader, post_norm, device, perturbation=None, mask_batch=None):
    feats, labels = [], []
    if perturbation is not None:
        perturbation = perturbation.to(device)
    for imgs_01, y in tqdm(loader, leave=False):
        imgs_01 = imgs_01.to(device, non_blocking=True)
        if perturbation is not None:
            imgs_01 = torch.clamp(imgs_01 + perturbation, 0.0, 1.0)
        if mask_batch is not None:
            imgs_01 = apply_fft_filter_batch(imgs_01, mask_batch)
        f = model(post_norm(imgs_01))
        feats.append(f.cpu().numpy())
        labels.append(y.numpy())
    X = np.concatenate(feats, axis=0)
    y_true = np.concatenate(labels, axis=0)
    return float((clf.predict(X) == y_true).mean())


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(device, image_size=args.image_size)
    with open(args.probe_path, "rb") as f:
        clf = pickle.load(f)

    pre_norm = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
    ])
    post_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    val_ds = LabeledHistologyDataset(args.val_dir, pre_norm)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    mask_batch = create_circular_mask(args.image_size, args.image_size, args.fft_radius, device)
    delta = torch.load(args.perturbation_path, map_location="cpu") if os.path.exists(args.perturbation_path) else None

    acc_clean = evaluate(model, clf, val_loader, post_norm, device)
    acc_clean_fft = evaluate(model, clf, val_loader, post_norm, device, mask_batch=mask_batch)
    print(f"Clean (no defense):        {acc_clean * 100:.2f}%")
    print(f"Clean + FFT (r={args.fft_radius}):       {acc_clean_fft * 100:.2f}%")
    if delta is not None:
        acc_atk = evaluate(model, clf, val_loader, post_norm, device, perturbation=delta)
        acc_atk_fft = evaluate(model, clf, val_loader, post_norm, device, perturbation=delta, mask_batch=mask_batch)
        print(f"Attacked (no defense):     {acc_atk * 100:.2f}%")
        print(f"Attacked + FFT (r={args.fft_radius}):    {acc_atk_fft * 100:.2f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate FFT low-pass defense on UNI2-h")
    p.add_argument("--val-dir", type=str, default="/scratch/hmaurya/PGD/CRC-VAL-HE-7K")
    p.add_argument("--perturbation-path", type=str, default="utap_perturbation.pt")
    p.add_argument("--probe-path", type=str, default="uni2h_lbfgs_probe.pkl")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--fft-radius", type=int, default=50)
    main(p.parse_args())
