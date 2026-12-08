#!/usr/bin/env python3
"""
Benchmark UNI2-h on CRC-VAL-HE-7K (clean vs. UTAP attacked) using a converged
L-BFGS logistic regression linear probe trained on NCT-CRC-HE-100K embeddings,
matching the UTAP paper (Nature Light: Science & Applications, 2026).
"""

import argparse
import glob
import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.linear_model import LogisticRegression
from PIL import Image
from tqdm import tqdm

from train_utap_uni import get_model


class LabeledHistologyDataset(Dataset):
    def __init__(self, data_dir, transform_pre_norm):
        self.transform = transform_pre_norm
        self.samples = []
        self.classes = sorted(
            d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
        )
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        for cls_name, idx in self.class_to_idx.items():
            cls_dir = os.path.join(data_dir, cls_name)
            for ext in ("*.tif", "*.jpg", "*.png"):
                for p in sorted(glob.glob(os.path.join(cls_dir, ext))):
                    self.samples.append((p, idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, label = self.samples[idx]
        img = Image.open(p).convert("RGB")
        return self.transform(img), label


@torch.no_grad()
def extract_features(model, loader, normalize_fn, device, perturbation=None):
    feats, labels = [], []
    if perturbation is not None:
        perturbation = perturbation.to(device)
    for imgs_01, y in tqdm(loader, leave=False):
        imgs_01 = imgs_01.to(device, non_blocking=True)
        if perturbation is not None:
            imgs_01 = torch.clamp(imgs_01 + perturbation, 0.0, 1.0)
        x = normalize_fn(imgs_01)
        f = model(x)
        feats.append(f.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(device, image_size=args.image_size)

    pre_norm = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
    ])
    post_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    val_ds = LabeledHistologyDataset(args.val_dir, pre_norm)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    if os.path.exists(args.probe_path):
        print(f"Loading cached linear probe from {args.probe_path}")
        with open(args.probe_path, "rb") as f:
            clf = pickle.load(f)
    else:
        print(f"Extracting training features from {args.train_dir}...")
        train_ds = LabeledHistologyDataset(args.train_dir, pre_norm)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        X_train, y_train = extract_features(model, train_loader, post_norm, device)
        print("Fitting L-BFGS logistic regression probe (max_iter=100)...")
        clf = LogisticRegression(solver="lbfgs", max_iter=100, C=1.0)
        clf.fit(X_train, y_train)
        with open(args.probe_path, "wb") as f:
            pickle.dump(clf, f)

    X_clean, y_val = extract_features(model, val_loader, post_norm, device, perturbation=None)
    preds_clean = clf.predict(X_clean)
    acc_clean = (preds_clean == y_val).mean()
    print(f"Clean Accuracy: {acc_clean * 100:.2f}%")

    if os.path.exists(args.perturbation_path):
        delta = torch.load(args.perturbation_path, map_location="cpu")
        X_atk, _ = extract_features(model, val_loader, post_norm, device, perturbation=delta)
        preds_atk = clf.predict(X_atk)
        acc_atk = (preds_atk == y_val).mean()
        print(f"Attacked Accuracy: {acc_atk * 100:.2f}% (Drop: {(acc_clean - acc_atk) * 100:.2f}%)")
        for idx, cls_name in enumerate(val_ds.classes):
            m = y_val == idx
            print(
                f"  {cls_name:5s}: clean={(preds_clean[m] == y_val[m]).mean()*100:5.1f}% | "
                f"attacked={(preds_atk[m] == y_val[m]).mean()*100:5.1f}%"
            )
    else:
        print(f"Perturbation not found at {args.perturbation_path}; skipped attacked eval.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Benchmark UNI2-h clean vs. UTAP")
    p.add_argument("--train-dir", type=str, default="/scratch/hmaurya/PGD/NCT-CRC-HE-100K")
    p.add_argument("--val-dir", type=str, default="/scratch/hmaurya/PGD/CRC-VAL-HE-7K")
    p.add_argument("--perturbation-path", type=str, default="utap_perturbation.pt")
    p.add_argument("--probe-path", type=str, default="uni2h_lbfgs_probe.pkl")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=128)
    main(p.parse_args())
