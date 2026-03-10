import argparse
import os
import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.dataset import HandwritingDataset, handwriting_collate_fn
from src.model import CRNN
from src.utils import LabelEncoder, compute_cer, compute_wer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_label_data(labels_path: str) -> Tuple[List[str], List[str]]:
    with open(labels_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    image_paths: List[str] = []
    labels: List[str] = []
    base_dir = os.path.dirname(labels_path)

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 2:
            continue

        filename = parts[0]
        label = " ".join(parts[1:])
        image_path = os.path.join(base_dir, filename)
        if os.path.exists(image_path):
            image_paths.append(image_path)
            labels.append(label)

    return image_paths, labels


def save_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    encoder: LabelEncoder,
    img_height: int,
    img_width: int,
) -> None:
    checkpoint = {
        "model_state": model.state_dict(),
        "vocab": "".join(encoder.characters),
        "img_height": img_height,
        "img_width": img_width,
    }
    torch.save(checkpoint, checkpoint_path)


def evaluate(model: nn.Module, loader: DataLoader, encoder: LabelEncoder, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_cer = 0.0
    total_wer = 0.0
    num_samples = 0

    with torch.no_grad():
        for images, targets, target_lengths in loader:
            images = images.to(device)
            logits = model(images)
            decoded_preds = encoder.decode_greedy(logits)

            ts = targets.cpu().numpy()
            tls = target_lengths.cpu().numpy()

            decoded_targets: List[str] = []
            start = 0
            for length in tls:
                t = ts[start : start + length].tolist()
                decoded_targets.append(encoder.decode(t, remove_blank=False))
                start += length

            for pred, target in zip(decoded_preds, decoded_targets):
                total_cer += compute_cer(pred, target)
                total_wer += compute_wer(pred, target)
                num_samples += 1

    if num_samples == 0:
        return 0.0, 0.0

    return total_cer / num_samples, total_wer / num_samples


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.save_dir, exist_ok=True)

    image_paths, labels = load_label_data(args.labels_path)
    print(f"Found {len(image_paths)} samples.")
    if len(image_paths) < 20:
        raise ValueError("Need at least 20 samples to train a useful model.")

    all_chars = "".join(labels)
    label_encoder = LabelEncoder(all_chars)
    print(f"Vocab size: {len(label_encoder.characters)}")

    vocab_path = os.path.join(args.save_dir, "vocab.txt")
    with open(vocab_path, "w", encoding="utf-8") as f:
        f.write("".join(label_encoder.characters))

    dataset = HandwritingDataset(
        image_paths=image_paths,
        labels=labels,
        label_encoder=label_encoder,
        img_height=args.img_height,
        img_width=args.img_width,
    )

    val_size = max(1, int(len(dataset) * args.val_split))
    train_size = len(dataset) - val_size
    if train_size <= 0:
        raise ValueError("Validation split is too large for this dataset.")

    train_ds, val_ds = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=handwriting_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=handwriting_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    num_classes = len(label_encoder.characters) + 1
    model = CRNN(img_height=args.img_height, num_classes=num_classes).to(device)

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
    )

    best_cer = float("inf")
    epochs_without_improvement = 0

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for images, targets, target_lengths in pbar:
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            logits = model(images)
            logits_tbc = logits.permute(1, 0, 2)
            log_probs = nn.functional.log_softmax(logits_tbc, dim=2)

            feature_w = logits.size(1)
            input_lengths = torch.full(
                size=(images.size(0),),
                fill_value=feature_w,
                dtype=torch.long,
                device=device,
            )

            loss = criterion(log_probs, targets, input_lengths, target_lengths)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        val_cer, val_wer = evaluate(model, val_loader, label_encoder, device)
        scheduler.step(val_cer)

        avg_loss = epoch_loss / max(1, len(train_loader))
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1}: loss={avg_loss:.4f}, val_cer={val_cer:.4f}, "
            f"val_wer={val_wer:.4f}, lr={current_lr:.6f}"
        )

        if val_cer < best_cer:
            best_cer = val_cer
            epochs_without_improvement = 0
            save_checkpoint(
                model=model,
                checkpoint_path=os.path.join(args.save_dir, "best_model.pth"),
                encoder=label_encoder,
                img_height=args.img_height,
                img_width=args.img_width,
            )
            print(f"Saved best model with CER={best_cer:.4f}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.early_stopping_patience:
            print("Stopping early due to no validation CER improvement.")
            break

    save_checkpoint(
        model=model,
        checkpoint_path=os.path.join(args.save_dir, "last_model.pth"),
        encoder=label_encoder,
        img_height=args.img_height,
        img_width=args.img_width,
    )
    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_path", type=str, required=True, help="Path to labels.txt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--img_height", type=int, default=32)
    parser.add_argument("--img_width", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--early_stopping_patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default=".")
    train(parser.parse_args())
