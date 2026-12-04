"""GAN-based anomaly detection for deepfakes (GANomaly, Akcay et al. 2018) - Hugging Face only.

Idea: train an encoder-decoder-encoder GAN on REAL faces only. On real faces the latent code
of an image and of its reconstruction agree; on faces with unfamiliar (manipulated) texture
they don't. The anomaly score is the squared latent difference ("latent"); a second score,
the mean pixel reconstruction error ("recon"), is read from the same model. HIGHER score
means more likely fake. No fake images are used for training.

Uses the crops.csv and splits.csv written by the LBP project's HF pipeline (paths in
configs/hf.yaml), so the split (80/10/10) is identical for every method.

What it reports (rows appended to results/benchmark.csv, same columns as the LBP project):
  - accuracy, F1, AUC, EER on the test split; the decision threshold is chosen on the
    validation split only (this is the only place fake images are used besides testing);
  - model size: saved weights file and number of parameters;
  - inference speed: end-to-end per-image latency (resize + network + score), one image at a time;
  - interpretability: a figure of inputs, reconstructions and pixel-error maps.

  # quick smoke test first (a minute or two):
  python src/ganomaly.py --config configs/hf.yaml --max-train 200 --epochs 1 --tag ganomaly_smoke

  # real run:
  python src/ganomaly.py --config configs/hf.yaml --epochs 15 --tag hf_main

Requires: pip install torch matplotlib
"""
import argparse
import copy
import os
import platform
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

from common import load_config, resolve


# ----------------------------- metrics ---------------------------------------------

def eer(y, s):
    """Equal error rate from the ROC curve."""
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def best_threshold(y, s):
    """Score cutoff that maximizes accuracy on (y, s). Predict fake when score >= cutoff."""
    fpr, tpr, thr = roc_curve(y, s)
    n_pos, n_neg = float(np.sum(y == 1)), float(np.sum(y == 0))
    acc = (tpr * n_pos + (1 - fpr) * n_neg) / (n_pos + n_neg)
    return float(thr[int(np.argmax(acc))])


def test_metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    return {"test_auc": float(roc_auc_score(y, s)), "test_acc": float(accuracy_score(y, pred)),
            "test_f1": float(f1_score(y, pred)), "test_eer": eer(y, s)}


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

def train(X_real, args, device, eval_fn=None):
    """Train on real faces. If eval_fn is given, it is called after every epoch and its
    validation AUCs are recorded. Returns (generator, history list of dicts)."""
    history = []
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
        rec = {"epoch": epoch, "loss_g": tot[0], "loss_d": tot[1], "recon_l1": tot[2],
               "val_auc_latent": np.nan, "val_auc_recon": np.nan}
        msg = (f"  epoch {epoch:3d}/{args.epochs}  G {tot[0]:.4f}  D {tot[1]:.4f}  "
               f"recon-L1 {tot[2]:.4f}")
        if eval_fn is not None:
            rec["val_auc_latent"], rec["val_auc_recon"] = eval_fn(G)
            msg += (f"  | val AUC latent {rec['val_auc_latent']:.3f}  "
                    f"recon {rec['val_auc_recon']:.3f}")
        history.append(rec)
        print(msg)
    return G, history


def save_history(history, out_csv, out_png):
    """Per-epoch losses and validation AUC, as a table and a two-panel figure."""
    h = pd.DataFrame(history)
    h.to_csv(out_csv, index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(h["epoch"], h["loss_g"], label="generator loss")
    ax[0].plot(h["epoch"], h["loss_d"], label="discriminator loss")
    ax[0].plot(h["epoch"], h["recon_l1"], label="reconstruction L1")
    ax[0].set_xlabel("epoch")
    ax[0].set_title("Training loss (real faces only)")
    ax[0].legend(fontsize=8)
    ax[1].plot(h["epoch"], h["val_auc_latent"], label="latent score")
    ax[1].plot(h["epoch"], h["val_auc_recon"], label="reconstruction score")
    ax[1].axhline(0.5, color="grey", lw=0.8, ls="--")
    ax[1].set_xlabel("epoch")
    ax[1].set_title("Validation AUC (0.5 = chance)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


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


# ----------------------------- speed -----------------------------------------------

@torch.no_grad()
def time_model(G, paths, args):
    """Per-image latency, one image at a time: resize + tensor + network + both scores."""
    dev = torch.device(args.latency_device)
    Gc = copy.deepcopy(G).to(dev).eval()
    imgs = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths]
    imgs = [g for g in imgs if g is not None]
    prev = torch.get_num_threads()
    torch.set_num_threads(args.latency_threads)

    def prep(g):
        small = cv2.resize(g, (args.size, args.size), interpolation=cv2.INTER_AREA)
        return to_tensor(small[None]).to(dev)

    def run(x):
        xh, z, zh = Gc(x)
        return float(((z - zh) ** 2).mean()), float((xh - x).abs().mean())  # float() syncs

    pre, mod = [], []
    try:
        for g in imgs[:10]:  # warm-up
            run(prep(g))
        for _ in range(args.repeats):
            for g in imgs:
                t0 = time.perf_counter()
                x = prep(g)
                t1 = time.perf_counter()
                run(x)
                t2 = time.perf_counter()
                pre.append(t1 - t0)
                mod.append(t2 - t1)
    finally:
        torch.set_num_threads(prev)
    total_ms = (np.array(pre) + np.array(mod)) * 1000.0
    return {"latency_ms_median": float(np.median(total_ms)),
            "latency_ms_p95": float(np.percentile(total_ms, 95)),
            "feature_ms": float(np.median(pre) * 1000.0),
            "classifier_ms": float(np.median(mod) * 1000.0),
            "throughput_img_s": float(1000.0 / total_ms.mean())}


# ----------------------------- interpretability ------------------------------------

@torch.no_grad()
def error_map_figure(G, Xt, meta, device, n, out_png):
    """Inputs, reconstructions and pixel-error maps for some real and fake test images."""
    G.eval()
    y = meta["label"].to_numpy()
    rng = np.random.default_rng(0)
    half = max(n // 2, 1)
    r_idx = rng.choice(np.where(y == 0)[0], min(half, int((y == 0).sum())), replace=False)
    f_idx = rng.choice(np.where(y == 1)[0], min(half, int((y == 1).sum())), replace=False)
    pick = np.concatenate([r_idx, f_idx]).astype(int)
    x = to_tensor(Xt[pick]).to(device)
    xh, z, zh = G(x)
    orig, rec = x.cpu().numpy()[:, 0], xh.cpu().numpy()[:, 0]
    err = np.abs(orig - rec)
    lat = ((z - zh) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
    k = len(pick)
    vmax = float(err.max()) + 1e-8
    fig, axes = plt.subplots(3, k, figsize=(1.7 * k, 5.6), squeeze=False)
    for j in range(k):
        axes[0, j].imshow(orig[j], cmap="gray", vmin=-1, vmax=1)
        axes[0, j].set_title(f"{'real' if y[pick[j]] == 0 else 'fake'}\nscore {lat[j]:.3f}",
                             fontsize=8)
        axes[1, j].imshow(rec[j], cmap="gray", vmin=-1, vmax=1)
        axes[2, j].imshow(err[j], cmap="magma", vmin=0, vmax=vmax)
        for r in range(3):
            axes[r, j].axis("off")
    fig.suptitle("top: input   middle: reconstruction   bottom: pixel error (brighter = larger)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ----------------------------- main ------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hf.yaml")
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
                    help="cap on real training images (for quick tests)")
    ap.add_argument("--tag", default="hf_main")
    ap.add_argument("--device", default=None, help="training device: cuda or cpu (default: auto)")
    ap.add_argument("--latency-device", default="cpu",
                    help="device for the speed test (cpu keeps it comparable with LBP/frequency)")
    ap.add_argument("--latency-threads", type=int, default=1,
                    help="CPU threads for the speed test (1 = single core)")
    ap.add_argument("--n-latency", type=int, default=200, help="test images used for timing")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-figs", type=int, default=8, help="images in the error-map figure")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"training device: {device}")

    crops = pd.read_csv(resolve(cfg["paths"]["crops_csv"]))
    splits = pd.read_csv(resolve(cfg["paths"]["splits"]))[["video_id", "split"]]
    df = crops.merge(splits, on="video_id", how="inner").reset_index(drop=True)

    real = df[(df["split"] == "train") & (df["label"] == 0)]
    if args.max_train:
        real = real.sample(min(len(real), args.max_train), random_state=seed)
    X_real, _ = load_images(real["crop_path"].tolist(), args.size)

    val = df[df["split"] == "val"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    Xv, kv = load_images(val["crop_path"].tolist(), args.size)
    val = val[kv].reset_index(drop=True)
    Xt, kt = load_images(test["crop_path"].tolist(), args.size)
    test = test[kt].reset_index(drop=True)
    yv, yt = val["label"].to_numpy(), test["label"].to_numpy()
    print(f"real training images {len(X_real)}, validation {len(val)}, test {len(test)}")

    print(f"\nTraining for {args.epochs} epochs on real faces only")
    def eval_fn(model):  # validation AUC only, so the test split stays untouched
        lv, rv = score_images(model, Xv, device)
        return float(roc_auc_score(yv, lv)), float(roc_auc_score(yv, rv))

    G, history = train(X_real, args, device, eval_fn)

    out_dir = resolve(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_history(history, out_dir / f"ganomaly_{args.tag}_epochs.csv",
                 out_dir / f"epochs_ganomaly_{args.tag}.png")
    wpath = out_dir / f"ganomaly_{args.tag}.pt"
    torch.save(G.state_dict(), wpath)
    n_params = int(sum(p.numel() for p in G.parameters()))

    lat_v, rec_v = score_images(G, Xv, device)
    lat_t, rec_t = score_images(G, Xt, device)
    pd.DataFrame({"video_id": test["video_id"], "label": yt, "latent_score": lat_t,
                  "recon_score": rec_t}).to_csv(out_dir / f"ganomaly_{args.tag}_test_scores.csv",
                                                index=False)

    print("\nTiming inference ...")
    rng = np.random.default_rng(seed)
    ids = rng.choice(test["video_id"].to_numpy(), size=min(args.n_latency, len(test)),
                     replace=False)
    path_of = dict(zip(test["video_id"], test["crop_path"]))
    timing = time_model(G, [path_of[v] for v in ids], args)

    png = out_dir / f"interp_ganomaly_{args.tag}.png"
    error_map_figure(G, Xt, test, device, args.n_figs, png)
    note = ("pixel error maps show where a face is hard to reconstruct; "
            "the latent score itself has no spatial explanation")

    cpu = f"{platform.processor() or platform.machine()} ({os.cpu_count()} threads)"
    rows = []
    for name, sv, st in (("GANomaly (latent)", lat_v, lat_t), ("GANomaly (recon)", rec_v, rec_t)):
        thr = best_threshold(yv, sv)
        res = test_metrics(yt, st, thr)
        row = dict(tag=args.tag, method=name, classifier="-",
                   hyperparameter=f"{args.epochs} epochs, {args.size}x{args.size}",
                   val_auc=float(roc_auc_score(yv, sv)), threshold=thr, n_features=np.nan,
                   model_file_kb=wpath.stat().st_size / 1024.0, stored_values=n_params,
                   interpretability=note, cpu=cpu, latency_device=args.latency_device,
                   n_train=len(X_real), n_val=len(val), n_test=len(test))
        row.update(res)
        row.update(timing)
        rows.append(row)
        print(f"{name}: test AUC {res['test_auc']:.3f}  acc {res['test_acc']:.3f}  "
              f"F1 {res['test_f1']:.3f}  | mean score real {st[yt == 0].mean():.4f} / "
              f"fake {st[yt == 1].mean():.4f}")
    print(f"latency {timing['latency_ms_median']:.2f} ms/image, "
          f"{row['model_file_kb']:.0f} KB, {n_params:,} parameters")

    out = out_dir / "benchmark.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"\nResults appended to {out}")
    print("Note: AUC below 0.5 means fakes reconstructed MORE consistently than reals.")


if __name__ == "__main__":
    main()
