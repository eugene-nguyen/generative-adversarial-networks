
"""GAN-based anomaly detection for deepfakes (GANomaly, Akcay et al. 2018).
 
Idea: train a GAN-style encoder-decoder-encoder on REAL faces only. On real faces the
latent code of an image and of its reconstruction agree; on faces with unfamiliar
(manipulated) texture they don't. The anomaly score is the squared latent difference, so a
HIGHER score means "more likely fake". No fake examples are used for training.
 
Uses the crops.csv and splits.csv produced by the separate LBP project (paths in
configs/default.yaml), so results are directly comparable. For each training source it trains on that source's real
train-split faces, then scores the test split of every source (within and cross-dataset),
and appends rows to results/results.csv with model="ganomaly".
 
  # quick smoke test first (a minute or two):
  python src/ganomaly.py --max-train 200 --epochs 1 --tag ganomaly_smoke
 
  # real run:
  python src/ganomaly.py --epochs 15 --tag ganomaly_64
 
Requires: pip install torch
"""
import argparse
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
 
from common import load_config, resolve
 
 
def eer(y, s):
    """Equal error rate from the ROC curve."""
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)
 
 
# ----------------------------- data ------------------------------------------------
 
def load_images(paths, size):
    """Read crops as grayscale, resize to size x size. Returns (uint8 array, keep mask)."""
    out = np.empty((len(paths), size, size), dtype=np.uint8)
    keep = np.ones(len(paths), dtype=bool)
    for i, p in enumerate(paths):
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is None:
            keep[i] = False
            continue
        out[i] = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    return out[keep], keep
 
 
def to_tensor(batch_u8):
    """uint8 (N,H,W) -> float tensor (N,1,H,W) scaled to [-1, 1]."""
    t = torch.from_numpy(batch_u8).float().div_(127.5).sub_(1.0)
    return t.unsqueeze(1)
 
 
# ----------------------------- model -----------------------------------------------
 
def widths(size, ndf=64):
    """Channel width after each stride-2 conv, until the feature map is 4x4."""
    w, s = [ndf], size // 2
    while s > 4:
        w.append(min(w[-1] * 2, 512))
        s //= 2
    return w
 
 
class Encoder(nn.Module):
    """Image -> (B, out_ch, 1, 1). Also used as the discriminator (out_ch=1)."""
 
    def __init__(self, size, nc, out_ch, ndf=64):
        super().__init__()
        w = widths(size, ndf)
        layers = [nn.Conv2d(nc, w[0], 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True)]
        for i in range(1, len(w)):
            layers += [nn.Conv2d(w[i - 1], w[i], 4, 2, 1, bias=False),
                       nn.BatchNorm2d(w[i]), nn.LeakyReLU(0.2, True)]
        self.features = nn.Sequential(*layers)
        self.last = nn.Conv2d(w[-1], out_ch, 4, 1, 0, bias=False)
 
    def forward(self, x):
        return self.last(self.features(x))
 
 
class Decoder(nn.Module):
    """Latent (B, nz, 1, 1) -> image (B, nc, size, size) in [-1, 1]."""
 
    def __init__(self, size, nc, nz, ndf=64):
        super().__init__()
        w = widths(size, ndf)
        layers = [nn.ConvTranspose2d(nz, w[-1], 4, 1, 0, bias=False),
                  nn.BatchNorm2d(w[-1]), nn.ReLU(True)]
        for i in range(len(w) - 1, 0, -1):
            layers += [nn.ConvTranspose2d(w[i], w[i - 1], 4, 2, 1, bias=False),
                       nn.BatchNorm2d(w[i - 1]), nn.ReLU(True)]
        layers += [nn.ConvTranspose2d(w[0], nc, 4, 2, 1, bias=False), nn.Tanh()]
        self.net = nn.Sequential(*layers)
 
    def forward(self, z):
        return self.net(z)
 
 
class Generator(nn.Module):
    """encoder -> decoder -> second encoder. Returns (reconstruction, z, z_hat)."""
 
    def __init__(self, size, nc, nz):
        super().__init__()
        self.enc1 = Encoder(size, nc, nz)
        self.dec = Decoder(size, nc, nz)
        self.enc2 = Encoder(size, nc, nz)
 
    def forward(self, x):
        z = self.enc1(x)
        xh = self.dec(z)
        zh = self.enc2(xh)
        return xh, z, zh
 
 
def init_weights(m):
    name = m.__class__.__name__
    if "Conv" in name:
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif "BatchNorm" in name:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
 
 
# ----------------------------- train / score ---------------------------------------
 
def train(X_real, args, device):
    size, nz = args.size, args.nz
    G = Generator(size, 1, nz).to(device)
    D = Encoder(size, 1, 1).to(device)
    G.apply(init_weights)
    D.apply(init_weights)
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    mse, l1, bce = nn.MSELoss(), nn.L1Loss(), nn.BCEWithLogitsLoss()
 
    n = len(X_real)
    bs = min(args.batch_size, n)
    for epoch in range(1, args.epochs + 1):
        G.train()
        D.train()
        perm = np.random.permutation(n)
        tot = np.zeros(3)
        steps = 0
        for i in range(0, n - bs + 1, bs):  # full batches only (BatchNorm needs > 1)
            x = to_tensor(X_real[perm[i:i + bs]]).to(device)
 
            # generator step: feature-matching adversarial + reconstruction + latent loss
            xh, z, zh = G(x)
            feat_real = D.features(x).detach()
            feat_fake = D.features(xh)
            l_adv = mse(feat_fake, feat_real)
            l_con = l1(xh, x)
            l_enc = mse(zh, z)
            loss_g = args.w_adv * l_adv + args.w_con * l_con + args.w_enc * l_enc
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()
 
            # discriminator step: real vs reconstructed
            real_logit = D(x).view(-1)
            fake_logit = D(xh.detach()).view(-1)
            loss_d = 0.5 * (bce(real_logit, torch.ones_like(real_logit)) +
                            bce(fake_logit, torch.zeros_like(fake_logit)))
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
            if loss_d.item() < 1e-5:  # discriminator collapsed: reinitialize (as in the paper)
                D.apply(init_weights)
 
            tot += [loss_g.item(), loss_d.item(), l_con.item()]
            steps += 1
        tot /= max(steps, 1)
        print(f"  epoch {epoch:3d}/{args.epochs}  G {tot[0]:.4f}  D {tot[1]:.4f}  "
              f"recon-L1 {tot[2]:.4f}")
    return G
 
 
@torch.no_grad()
def score_images(G, X_u8, device, bs=256):
    """Two anomaly scores per image (higher = more anomalous):
    latent: mean squared difference between z and z_hat (the GANomaly score)
    recon:  mean absolute pixel error between the image and its reconstruction
    """
    G.eval()
    lat, rec = [], []
    for i in range(0, len(X_u8), bs):
        x = to_tensor(X_u8[i:i + bs]).to(device)
        xh, z, zh = G(x)
        lat.append(((z - zh) ** 2).mean(dim=(1, 2, 3)).cpu().numpy())
        rec.append((xh - x).abs().mean(dim=(1, 2, 3)).cpu().numpy())
    return np.concatenate(lat), np.concatenate(rec)
 
 
def evaluate_scores(y, s, vids):
    """Threshold-free metrics only: a raw anomaly score has no natural 0 cutoff."""
    res = {"frame_auc": roc_auc_score(y, s), "frame_eer": eer(y, s)}
    d = pd.DataFrame({"v": vids, "y": y, "s": s}).groupby("v").agg(
        y=("y", "first"), s=("s", "mean"))
    if d["y"].nunique() == 2:
        res["video_auc"] = roc_auc_score(d["y"], d["s"])
        res["video_eer"] = eer(d["y"], d["s"])
    return res
 
 
# ----------------------------- main ------------------------------------------------
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--train-source", default=None,
                    help="train on this source only (default: train one model per source)")
    ap.add_argument("--size", type=int, default=64, choices=[32, 64, 128],
                    help="image size fed to the network (crops are downsized to this)")
    ap.add_argument("--nz", type=int, default=100, help="latent size")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w-adv", type=float, default=1.0)
    ap.add_argument("--w-con", type=float, default=50.0)
    ap.add_argument("--w-enc", type=float, default=1.0)
    ap.add_argument("--max-train", type=int, default=None,
                    help="cap on real training images per source (for quick tests)")
    ap.add_argument("--tag", default="ganomaly")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    args = ap.parse_args()
 
    cfg = load_config(args.config)
    seed = cfg["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device: {device}")
 
    crops = pd.read_csv(resolve(cfg["paths"]["crops_csv"]))
    splits = pd.read_csv(resolve(cfg["paths"]["splits"]))[["video_id", "split"]]
    df = crops.merge(splits, on="video_id", how="inner").reset_index(drop=True)
    sources = sorted(df["source"].unique())
    train_sources = [args.train_source] if args.train_source else sources
 
    # Load test images once per source.
    test_data = {}
    for s in sources:
        t = df[(df["source"] == s) & (df["split"] == "test")].reset_index(drop=True)
        if t["label"].nunique() < 2:
            print(f"note: {s} test split lacks both classes; skipped as a test set")
            continue
        X, keep = load_images(t["crop_path"].tolist(), args.size)
        test_data[s] = (X, t[keep].reset_index(drop=True))
 
    out_dir = resolve(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for tr_s in train_sources:
        real = df[(df["source"] == tr_s) & (df["split"] == "train") & (df["label"] == 0)]
        if args.max_train:
            real = real.sample(min(len(real), args.max_train), random_state=seed)
        if len(real) < 2:
            print(f"skip {tr_s}: not enough real training images")
            continue
        X_real, _ = load_images(real["crop_path"].tolist(), args.size)
        print(f"\nTraining on {tr_s}: {len(X_real)} real images, {args.epochs} epochs")
        G = train(X_real, args, device)
        torch.save(G.state_dict(), out_dir / f"{args.tag}_{tr_s}.pt")
 
        score_rows = []
        for te_s, (X, meta) in test_data.items():
            s_lat, s_rec = score_images(G, X, device)
            y_te = meta["label"].to_numpy()
            for name, s in (("ganomaly", s_lat), ("ganomaly_recon", s_rec)):
                res = evaluate_scores(y_te, s, meta["video_id"].to_numpy())
                # Average score per class: shows which way the score leans.
                res["mean_score_real"] = float(s[y_te == 0].mean())
                res["mean_score_fake"] = float(s[y_te == 1].mean())
                res.update(model=name, train=tr_s, test=te_s, tag=args.tag,
                           setting="within" if tr_s == te_s else "cross")
                rows.append(res)
                print(f"  [{name}] {tr_s} -> {te_s}: AUC {res['frame_auc']:.3f} "
                      f"(video {res.get('video_auc', float('nan')):.3f}), "
                      f"mean score real {res['mean_score_real']:.4f} / "
                      f"fake {res['mean_score_fake']:.4f}")
            m = meta[["video_id", "source", "label"]].copy()
            m["score"] = s_lat
            m["recon_score"] = s_rec
            m["train_source"] = tr_s
            score_rows.append(m)
        if score_rows:
            pd.concat(score_rows).to_csv(out_dir / f"{args.tag}_scores_{tr_s}.csv", index=False)
 
    if not rows:
        raise SystemExit("No results produced. Check crops.csv / splits.csv.")
    out = out_dir / "results.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"\nResults appended to {out}")
    print("Note: AUC below 0.5 means fakes reconstructed MORE consistently than reals.")
 
 
if __name__ == "__main__":
    main()
 