# deepfake-ganomaly

GAN-based anomaly detection (GANomaly-style) for manipulated faces. This is a separate
project from the LBP baseline: it reuses that project's face crops and train/val/test split
so the two methods can be compared fairly, but it has its own code, config and results.

Idea: train an encoder-decoder-encoder GAN on REAL faces only. A real face and its
reconstruction have similar latent codes; a face with unfamiliar texture does not. The
latent difference is the anomaly score (higher = more likely fake).

## Prerequisite

Run the LBP project through `crop_faces.py` and `make_splits.py` first. That produces
`data/crops.csv` and `data/splits.csv`. This project only reads them.

## Setup (Windows, PowerShell)

```powershell
cd deepfake-ganomaly
python -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Open `configs/default.yaml` and set `crops_csv` and `splits` to the real locations of the
two CSV files from the LBP project.

## Run

Quick smoke test first (a minute or two):

```powershell
python src/ganomaly.py --max-train 200 --epochs 1 --tag ganomaly_smoke
```

Then the real run:

```powershell
python src/ganomaly.py --epochs 15 --tag ganomaly_64
```

Options: `--size 128` for more texture detail (slower), `--train-source <name>` to train on
one dataset only, `--max-train N` to cap training images, `--device cpu|cuda`.

Outputs go to `results/`: `results.csv` (AUC/EER, within- and cross-dataset, model
`ganomaly`), per-image scores, and model weights (`*.pt`).

## Notes

- Metrics are AUC and EER only. A raw anomaly score has no natural cutoff for
  accuracy/F1.
- AUC below 0.5 means fakes reconstruct more consistently than real faces.
- This is a from-memory implementation of the GANomaly idea (loss weights, architecture
  details). Check it against the paper before describing it as a faithful reproduction.

## References (opened and checked)

- Akcay, Atapour-Abarghouei, Breckon. *GANomaly: Semi-Supervised Anomaly Detection via
  Adversarial Training.* 2018. https://arxiv.org/abs/1805.06725
- Rössler et al. *FaceForensics++: Learning to Detect Manipulated Facial Images.* ICCV 2019
  (hosts the DeepFakeDetection / DFD dataset). https://github.com/ondyari/faceforensics
- Frank et al. *Leveraging Frequency Analysis for Deep Fake Image Recognition.* ICML 2020.
  https://arxiv.org/abs/2003.08685
- Li, Sun, Poskitt, Wang. *How Generalizable are Deepfake Image Detectors? An Empirical
  Study.* https://arxiv.org/abs/2308.04177
- Ojala, Pietikäinen, Mäenpää. *Gray Scale and Rotation Invariant Texture Classification
  with Local Binary Patterns.* ECCV 2000. https://link.springer.com/doi/10.1007/3-540-45054-8_27
- Yasir, Kim. *Lightweight Deepfake Detection Based on Multi-Feature Fusion* (uses LBP among
  its features). 2025. https://arxiv.org/abs/2502.11763
