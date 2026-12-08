#!/usr/bin/env python3
"""
Train a Universal and Transferable Adversarial Perturbation (UTAP) for UNI2-h,
faithfully implementing Nature Light: Science & Applications (2026) s41377-026-02347-w:
  - Adaptive PGD minimizing [CLS] cosine similarity between clean & attacked embeddings
  - Pay No Attention (PNA): zero self-attention gradients during backprop
  - Patch-level random masking: 130 / 256 (~51%) 14x14 ViT tiles active per step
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
import timm
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

from utap_utils import pay_no_attention, random_patch_mask, seed_everything


def get_model(device, image_size=224, local_dir="./assets/ckpts/uni2-h/"):
    os.makedirs(local_dir, exist_ok=True)
    ckpt_path = os.path.join(local_dir, "pytorch_model.bin")
    if not os.path.exists(ckpt_path):
        print("Downloading UNI2-h checkpoint...")
        hf_hub_download(
            "MahmoodLab/UNI2-h",
            filename="pytorch_model.bin",
            local_dir=local_dir,
        )

    timm_kwargs = {
        "model_name": "vit_giant_patch14_224",
        "img_size": image_size,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": timm.layers.SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }
    model = timm.create_model(**timm_kwargs)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


class HistologyDataset(Dataset):
    def __init__(self, data_dir, transform_pre_norm, n_images_per_class, seed=42):
        self.transform_pre_norm = transform_pre_norm
        self.image_paths = []
        rng = random.Random(seed)

        class_dirs = sorted(
            d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
        )
        print(f"Found {len(class_dirs)} classes: {class_dirs}")

        for class_dir in class_dirs:
            class_path = os.path.join(data_dir, class_dir)
            all_images = sorted(
                glob.glob(os.path.join(class_path, "*.tif"))
                + glob.glob(os.path.join(class_path, "*.jpg"))
                + glob.glob(os.path.join(class_path, "*.png"))
            )
            if len(all_images) >= n_images_per_class:
                sampled = rng.sample(all_images, n_images_per_class)
            else:
                print(f"Warning: {class_dir} has only {len(all_images)} images. Using all.")
                sampled = all_images
            self.image_paths.extend(sampled)

        rng.shuffle(self.image_paths)
        print(f"Created dataset with {len(self.image_paths)} total images.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform_pre_norm(image)


def train_utap(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = get_model(device, image_size=args.image_size)

    transform_pre_norm = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
    ])
    transform_post_norm = transforms.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )

    dataset = HistologyDataset(
        data_dir=args.train_dir,
        transform_pre_norm=transform_pre_norm,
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
        f"UTAP (UNI2-h) | N={n_total}, epochs={args.epochs}, B={args.batch_size}, "
        f"eps={args.epsilon}/255 ({eps_scaled:.5f}), alpha={alpha:.2e}, "
        f"mask={args.n_mask_tiles}/256, PNA={not args.no_pna}"
    )

    for epoch in range(args.epochs):
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for images_01 in pbar:
            images_01 = images_01.to(device, non_blocking=True)

            if args.n_mask_tiles > 0:
                mask = random_patch_mask(
                    image_size=args.image_size,
                    patch_size=14,
                    n_active_tiles=args.n_mask_tiles,
                    device=device,
                    dtype=delta.dtype,
                )
                effective_delta = delta * mask
            else:
                effective_delta = delta

            attacked_01 = torch.clamp(images_01 + effective_delta, 0.0, 1.0)
            original_norm = transform_post_norm(images_01)
            attacked_norm = transform_post_norm(attacked_01)

            with torch.no_grad():
                original_features = model(original_norm)

            if args.no_pna:
                attacked_features = model(attacked_norm)
            else:
                with pay_no_attention(model):
                    attacked_features = model(attacked_norm)

            loss = cosine_sim(original_features, attacked_features).mean()

            if delta.grad is not None:
                delta.grad.zero_()
            loss.backward()

            with torch.no_grad():
                delta.data = torch.clamp(
                    delta.data - alpha * torch.sign(delta.grad.data),
                    -eps_scaled,
                    eps_scaled,
                )

            total_loss += loss.item()
            pbar.set_postfix(cos_sim=f"{loss.item():.4f}")

        print(f"Epoch {epoch + 1}/{args.epochs} | Avg Cosine Similarity: {total_loss / len(dataloader):.6f}")

    torch.save(delta.detach().cpu(), args.output_pt)
    vis_delta = (delta.detach().cpu() + eps_scaled) / (2.0 * eps_scaled)
    save_image(vis_delta, args.output_png)
    print(f"Saved perturbation to {args.output_pt} and visualization to {args.output_png}")


def parse_args():
    p = argparse.ArgumentParser(description="Train UTAP perturbation for UNI2-h")
    p.add_argument("--train-dir", type=str, default="/scratch/hmaurya/PGD/NCT-CRC-HE-100K")
    p.add_argument("--n-images-per-class", type=int, default=100)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--epsilon", type=float, default=20.0, help="L_inf budget in [0, 255]")
    p.add_argument("--theta", type=float, default=10.0, help="Adaptive PGD step scaling factor")
    p.add_argument("--n-mask-tiles", type=int, default=130, help="Active 14x14 tiles out of 256 (~51%)")
    p.add_argument("--no-pna", action="store_true", help="Disable Pay No Attention")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-pt", type=str, default="utap_perturbation.pt")
    p.add_argument("--output-png", type=str, default="utap_perturbation_visualization.png")
    return p.parse_args()


if __name__ == "__main__":
    train_utap(parse_args())
