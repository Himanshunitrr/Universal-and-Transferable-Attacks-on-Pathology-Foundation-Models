#!/usr/bin/env python3
"""
Zero-shot benchmark for CONCH on CRC-VAL-HE-7K (clean vs. UTAP attacked).
Fixes:
  - Uses matching default perturbation filename (`conch_utap_perturbation.pt`)
  - Uses CONCH's exact pre-norm transform (bicubic) for both clean & attacked passes
    without re-reading images from disk
  - Supports .tif, .jpg, .png and explicitly passes normalize=True
"""

import argparse
import glob
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import utils
from PIL import Image
from tqdm import tqdm

from conch.open_clip_custom import tokenize, get_tokenizer
from train_utap_conch import get_conch_model_and_transforms

CLASS_NAME_MAPPING = {
    "ADI": "Adipose",
    "BACK": "Background",
    "DEB": "Debris",
    "LYM": "Lymphocytes",
    "MUC": "Mucus",
    "MUS": "Smooth Muscle",
    "NORM": "Normal",
    "STR": "Stroma",
    "TUM": "Tumor",
}


class HistologyPreNormDataset(Dataset):
    def __init__(self, data_dir, pre_norm_transform):
        self.transform = pre_norm_transform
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
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        return self.transform(image), label, img_path


@torch.no_grad()
def evaluate_conch(
    model, text_embeddings, normalize_transform, loader, device, class_names,
    perturbation=None, save_samples=False, save_dir=None, num_to_save=0
):
    model.eval()
    num_classes = len(class_names)
    total_correct = 0
    total_samples = 0
    class_correct = torch.zeros(num_classes, device=device)
    class_total = torch.zeros(num_classes, device=device)

    saved_counts = None
    if save_samples and perturbation is not None and save_dir is not None:
        saved_counts = {cls: 0 for cls in class_names}
        for cls in class_names:
            os.makedirs(os.path.join(save_dir, cls), exist_ok=True)

    if perturbation is not None:
        perturbation = perturbation.to(device)

    for images_01, labels, img_paths in tqdm(loader, leave=False):
        images_01 = images_01.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if perturbation is not None:
            images_01 = torch.clamp(images_01 + perturbation, 0.0, 1.0)

        images_norm = normalize_transform(images_01)
        image_embeddings = model.encode_image(images_norm, normalize=True)
        similarities = image_embeddings @ text_embeddings.T
        preds = torch.argmax(similarities, dim=1)

        total_samples += labels.size(0)
        total_correct += (preds == labels).sum().item()
        for i in range(num_classes):
            m = labels == i
            class_total[i] += m.sum().item()
            class_correct[i] += (preds[m] == labels[m]).sum().item()

        if saved_counts is not None:
            for i in range(images_01.size(0)):
                cls_name = class_names[labels[i].item()]
                if saved_counts[cls_name] < num_to_save:
                    out_p = os.path.join(save_dir, cls_name, os.path.basename(img_paths[i]))
                    utils.save_image(images_01[i].detach().cpu(), out_p)
                    saved_counts[cls_name] += 1

    overall = total_correct / max(1, total_samples)
    per_class = {
        CLASS_NAME_MAPPING.get(class_names[i], class_names[i]): (
            class_correct[i] / (class_total[i] + 1e-6)
        ).item()
        for i in range(num_classes)
    }
    return overall, per_class


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, pre_norm, normalize_transform = get_conch_model_and_transforms(device, args.image_size)
    tokenizer = get_tokenizer()

    val_ds = HistologyPreNormDataset(args.val_dir, pre_norm)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    prompts = [f"This is an image of {CLASS_NAME_MAPPING.get(c, c)}" for c in val_ds.classes]
    tokenized = tokenize(texts=prompts, tokenizer=tokenizer).to(device)
    with torch.no_grad():
        text_embeddings = model.encode_text(tokenized, normalize=True)

    acc_clean, pc_clean = evaluate_conch(
        model, text_embeddings, normalize_transform, val_loader, device, val_ds.classes
    )
    print(f"CONCH Clean Accuracy: {acc_clean * 100:.2f}%")

    if os.path.exists(args.perturbation_path):
        delta = torch.load(args.perturbation_path, map_location="cpu")
        acc_atk, pc_atk = evaluate_conch(
            model, text_embeddings, normalize_transform, val_loader, device, val_ds.classes,
            perturbation=delta, save_samples=args.save_samples,
            save_dir=args.samples_dir, num_to_save=args.num_samples,
        )
        print(f"CONCH Attacked Accuracy: {acc_atk * 100:.2f}% (Drop: {(acc_clean - acc_atk)*100:.2f}%)")
        for k in pc_clean:
            print(f"  {k:15s}: clean={pc_clean[k]*100:5.1f}% | attacked={pc_atk[k]*100:5.1f}%")
    else:
        print(f"Perturbation not found at {args.perturbation_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Benchmark CONCH clean vs. UTAP")
    p.add_argument("--val-dir", type=str, default="/scratch/hmaurya/PGD/CRC-VAL-HE-7K")
    p.add_argument("--perturbation-path", type=str, default="conch_utap_perturbation.pt")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--save-samples", action="store_true")
    p.add_argument("--samples-dir", type=str, default="conch_attacked_samples")
    p.add_argument("--num-samples", type=int, default=5)
    main(p.parse_args())
