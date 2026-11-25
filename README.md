# GAN discriminator as a deepfake detector

Plan: train a DCGAN on real faces, reuse the discriminator as a real/fake
classifier, then compare against other detection methods using identical splits.

## Setup
    pip install -r requirements.txt   # for GPU, install torch from pytorch.org/get-started

## Data
Unzip the Hugging Face dataset (yashduhan/DeepFakeDetection) so it looks like:

    data/hf/train/{real,fake}/   data/hf/val/{real,fake}/   data/hf/test/{real,fake}/

Check the real folder layout inside the zip; adjust folder names if needed.

DFD (Kaggle) is video: extract frames, crop faces, and split BY VIDEO into
train/val/test so frames from one video never appear in two splits.
Put the result in data/dfd_frames/ using the same layout.

## Run
    python train_gan_detector.py --data data/hf --gan-epochs 10 --clf-epochs 5
    python train_gan_detector.py --data data/hf --eval-only --ckpt runs/detector.pt --cross-data data/dfd_frames

Outputs go to runs/ (generator.pt, discriminator_gan.pt, detector.pt).
Metrics printed: AUC, accuracy, precision, recall, F1. Seed is fixed (--seed).
