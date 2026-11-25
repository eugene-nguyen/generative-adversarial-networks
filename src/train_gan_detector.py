"""
GAN discriminator as a deepfake detector.

Phase 1: train a DCGAN on REAL faces only (generator vs discriminator).
Phase 2: reuse the discriminator's convolutional backbone, attach a new head,
         and fine-tune it as a real-vs-fake classifier on labeled data.
Then evaluate on the test split (AUC, accuracy, precision, recall, F1).

Expected data layout (ImageFolder style):
    data/<name>/train/real/*.jpg    data/<name>/train/fake/*.jpg
    data/<name>/val/real/*.jpg      data/<name>/val/fake/*.jpg
    data/<name>/test/real/*.jpg     data/<name>/test/fake/*.jpg

Usage:
    python train_gan_detector.py --data data/hf --gan-epochs 10 --clf-epochs 5
    python train_gan_detector.py --data data/hf --eval-only --ckpt runs/detector.pt \
        --cross-data data/dfd_frames
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

IMG = 64   # DCGAN works at 64x64; images are resized down from 256x256
NZ = 100   # latent size


# ---------------------------------------------------------------- models
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        def up(i, o, k=4, s=2, p=1):
            return [nn.ConvTranspose2d(i, o, k, s, p, bias=False),
                    nn.BatchNorm2d(o), nn.ReLU(True)]
        self.net = nn.Sequential(
            *up(NZ, 512, 4, 1, 0),   # 4x4
            *up(512, 256),           # 8x8
            *up(256, 128),           # 16x16
            *up(128, 64),            # 32x32
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),  # 64x64
            nn.Tanh())

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """features = conv backbone (reused later); head = single logit."""
    def __init__(self):
        super().__init__()
        def down(i, o, bn=True):
            layers = [nn.Conv2d(i, o, 4, 2, 1, bias=False)]
            if bn:
                layers.append(nn.BatchNorm2d(o))
            layers.append(nn.LeakyReLU(0.2, True))
            return layers
        self.features = nn.Sequential(
            *down(3, 64, bn=False),  # 32x32
            *down(64, 128),          # 16x16
            *down(128, 256),         # 8x8
            *down(256, 512),         # 4x4
            nn.Flatten())
        self.head = nn.Linear(512 * 4 * 4, 1)

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


# ----------------------------------------------------------------- data
def make_tf():
    return transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3)])


def load_split(root, split):
    ds = datasets.ImageFolder(os.path.join(root, split), transform=make_tf())
    assert set(ds.class_to_idx) == {"fake", "real"}, \
        f"expected 'real' and 'fake' folders, got {ds.class_to_idx}"
    return ds


def fake_label(ds, y):
    """ImageFolder sorts classes alphabetically (fake=0, real=1); we want fake=1."""
    return (y == ds.class_to_idx["fake"]).float()


def loader(ds, bs, shuffle, workers):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle,
                      num_workers=workers, pin_memory=True)


# --------------------------------------------------------------- phase 1
def train_gan(G, D, data_root, dev, epochs, bs, workers):
    ds = load_split(data_root, "train")
    real_idx = [i for i, (_, y) in enumerate(ds.samples)
                if y == ds.class_to_idx["real"]]
    dl = loader(Subset(ds, real_idx), bs, True, workers)
    bce = nn.BCEWithLogitsLoss()
    oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    for ep in range(epochs):
        for x, _ in tqdm(dl, desc=f"GAN epoch {ep + 1}/{epochs}"):
            x = x.to(dev)
            n = x.size(0)
            z = torch.randn(n, NZ, 1, 1, device=dev)
            fake = G(z)
            # discriminator step: real -> 1, generated -> 0
            oD.zero_grad()
            lD = bce(D(x), torch.ones(n, device=dev)) + \
                 bce(D(fake.detach()), torch.zeros(n, device=dev))
            lD.backward()
            oD.step()
            # generator step: try to fool D
            oG.zero_grad()
            lG = bce(D(fake), torch.ones(n, device=dev))
            lG.backward()
            oG.step()
        print(f"  epoch {ep + 1}: lossD={lD.item():.3f} lossG={lG.item():.3f}")


# --------------------------------------------------------------- phase 2
def finetune(D, data_root, dev, epochs, bs, workers):
    D.head = nn.Linear(512 * 4 * 4, 1).to(dev)  # fresh head: fake=1, real=0
    tr = load_split(data_root, "train")
    va = load_split(data_root, "val")
    dl = loader(tr, bs, True, workers)
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(D.parameters(), 1e-4)
    best_auc, best_state = -1, None
    for ep in range(epochs):
        D.train()
        for x, y in tqdm(dl, desc=f"Fine-tune epoch {ep + 1}/{epochs}"):
            x, y = x.to(dev), fake_label(tr, y).to(dev)
            opt.zero_grad()
            bce(D(x), y).backward()
            opt.step()
        m = evaluate(D, va, dev, bs, workers)
        print(f"  val: {m}")
        if m["auc"] > best_auc:
            best_auc = m["auc"]
            best_state = {k: v.clone() for k, v in D.state_dict().items()}
    D.load_state_dict(best_state)


@torch.no_grad()
def evaluate(D, ds, dev, bs, workers):
    D.eval()
    probs, ys = [], []
    for x, y in loader(ds, bs, False, workers):
        probs.append(torch.sigmoid(D(x.to(dev))).cpu())
        ys.append(fake_label(ds, y))
    p, y = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    pred = (p >= 0.5).astype(int)
    return {"auc": roc_auc_score(y, p), "acc": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0)}


# ----------------------------------------------------------------- main
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True, help="dataset root with train/val/test")
    a.add_argument("--cross-data", help="second dataset root for cross-dataset test")
    a.add_argument("--gan-epochs", type=int, default=10)
    a.add_argument("--clf-epochs", type=int, default=5)
    a.add_argument("--batch-size", type=int, default=128)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--out", default="runs")
    a.add_argument("--ckpt", help="detector checkpoint (for --eval-only)")
    a.add_argument("--eval-only", action="store_true")
    a.add_argument("--seed", type=int, default=42)
    a = a.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    os.makedirs(a.out, exist_ok=True)

    D = Discriminator().to(dev)
    if a.eval_only:
        D.load_state_dict(torch.load(a.ckpt, map_location=dev))
    else:
        G = Generator().to(dev)
        G.apply(init_weights)
        D.apply(init_weights)
        train_gan(G, D, a.data, dev, a.gan_epochs, a.batch_size, a.workers)
        torch.save(G.state_dict(), os.path.join(a.out, "generator.pt"))
        torch.save(D.state_dict(), os.path.join(a.out, "discriminator_gan.pt"))
        finetune(D, a.data, dev, a.clf_epochs, a.batch_size, a.workers)
        torch.save(D.state_dict(), os.path.join(a.out, "detector.pt"))

    print("TEST (same dataset):",
          evaluate(D, load_split(a.data, "test"), dev, a.batch_size, a.workers))
    if a.cross_data:
        print("TEST (cross-dataset):",
              evaluate(D, load_split(a.cross_data, "test"), dev, a.batch_size, a.workers))


if __name__ == "__main__":
    main()
