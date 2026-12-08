#!/usr/bin/env python3
"""
Train a Universal and Transferable Adversarial Perturbation (UTAP) for CONCH (ViT-B/16),
with Pay No Attention (PNA) and patch-level random masking (~51% of 14x14=196 tiles).
"""

import argparse
import glob
import os
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from tqdm import tqdm

from conch.open_clip_custom import create_model_from_pretrained
from utap_utils import pay_no_attention, random_patch_mask, seed_everything


def get_conch_model_and_transforms(device, image_size=224):
    model, conch_eval_transform = create_model_from_pretrained(
        "conch_ViT-B-16",
        checkpoint_path="hf_hub:MahmoodLab/conch",
    )
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    eval_ops = list(conch_eval_transform.transforms)
    if isinstance(eval_ops[-1], transforms.Normalize):
        normalize_transform = eval_ops[-1]
        pre_ops = eval_ops[:-1]
    else:
        normalize_transform = transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )
        pre_ops = eval_ops

    if not any(isinstance(op, transforms.ToTensor) for op in pre_ops):
        pre_ops.append(transforms.ToTensor())

    return model, transforms.Compose(pre_ops), normalize_transform


class HistologyDataset(Dataset):
    def __init__(self, data_dir, pre_norm_transform, n_images_per_class, seed=42):
        self.pre_norm_transform = pre_norm_transform
        self.image_paths = []
        rng = random.Random(seed)

        class_dirs = sorted(
            d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
        )
        for class_dir in class_dirs:
            class_path = os.path.join(data_dir, class_dir)
            all_images = sorted(
                glob.glob(os.path.join(class_path, "*.tif"))
                + glob.glob(os.path.join(class_path, "*.jpg"))
                + glob.glob(os.path.join(class_path, "*.png"))
            )
            sampled = (
                rng.sample(all_images, n_images_per_class)
                if len(all_images) >= n_images_per_class
                else all_images
            )
            self.image_paths.extend(sampled)

        rng.shuffle(self.image_paths)
        print(f"Created dataset with {len(self.image_paths)} images across {len(class_dirs)} classes.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.pre_norm_transform(img)


def train_utap_with_conch(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, pre_norm_transform, normalize_transform = get_conch_model_and_transforms(
        device, image_size=args.image_size
    )

    dataset = HistologyDataset(
        data_dir=args.train_dir,
        pre_norm_transform=pre_norm_transform,
        n_images_per_class=args.n_images_per_class,
        seed=args.seed,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    eps_scaled = args.epsilon / 255.0
    n_total = len(dataset)
    alpha = (args.epsilon * args.theta * args.batch_size) / (255.0 * args.epochs * n_total)
    delta = torch.zeros(1, 3, args.image_size, args.image_size, device=device, requires_grad=True)
    cosine_sim = nn.CosineSimilarity(dim=1)

    print(
        f"UTAP (CONCH) | N={n_total}, epochs={args.epochs}, B={args.batch_size}, "
        f"eps={args.epsilon}/255 ({eps_scaled:.5f}), alpha={alpha:.2e}, "
        f"mask={args.n_mask_tiles}/196, PNA={not args.no_pna}"
    )

    for epoch in range(args.epochs):
        running = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for images_01 in pbar:
            images_01 = images_01.to(device, non_blocking=True)

            if args.n_mask_tiles > 0:
                mask = random_patch_mask(
                    image_size=args.image_size,
                    patch_size=16,
                    n_active_tiles=args.n_mask_tiles,
                    device=device,
                    dtype=delta.dtype,
                )
                effective_delta = delta * mask
            else:
                effective_delta = delta

            attacked_01 = torch.clamp(images_01 + effective_delta, 0.0, 1.0)
            clean_in = normalize_transform(images_01)
            attack_in = normalize_transform(attacked_01)

            with torch.no_grad():
                clean_feat = model.encode_image(clean_in, normalize=True)

            if args.no_pna:
                attack_feat = model.encode_image(attack_in, normalize=True)
            else:
                with pay_no_attention(model):
                    attack_feat = model.encode_image(attack_in, normalize=True)

            loss = cosine_sim(clean_feat, attack_feat).mean()
            if delta.grad is not None:
                delta.grad.zero_()
            loss.backward()

            with torch.no_grad():
                delta.data = torch.clamp(
                    delta.data - alpha * torch.sign(delta.grad.data),
                    -eps_scaled,
                    eps_scaled,
                )

            running += loss.item()
            pbar.set_postfix(cos_sim=f"{loss.item():.4f}")

        print(f"Epoch {epoch + 1}/{args.epochs} | Avg Cosine Similarity: {running / len(dataloader):.6f}")

    torch.save(delta.detach().cpu(), args.output_pt)
    vis = (delta.detach().cpu() + eps_scaled) / (2.0 * eps_scaled)
    save_image(vis, args.output_png)
    print(f"Saved perturbation to {args.output_pt} and visualization to {args.output_png}")


def parse_args():
    p = argparse.ArgumentParser(description="Train UTAP perturbation for CONCH")
    p.add_argument("--train-dir", type=str, default="/scratch/hmaurya/PGD/NCT-CRC-HE-100K")
    p.add_argument("--n-images-per-class", type=int, default=100)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--epsilon", type=float, default=20.0)
    p.add_argument("--theta", type=float, default=10.0)
    p.add_argument("--n-mask-tiles", type=int, default=100, help="Active 16x16 tiles out of 196 (~51%)")
    p.add_argument("--no-pna", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-pt", type=str, default="conch_utap_perturbation.pt")
    p.add_argument("--output-png", type=str, default="conch_utap_perturbation_visualization.png")
    return p.parse_args()


if __name__ == "__main__":
    train_utap_with_conch(parse_args())
