import math
import time
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from config import (SEED, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT,
                    LEARNING_RATE, NUM_EPOCHS, CLIP_GRAD, CHECKPOINT_PATH, DEVICE)
from vocabulary import Vocabulary
from dataset import build_dataloaders, load_pairs, preprocess_pairs
from model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(model, loader, optimizer, criterion, clip, teacher_forcing=0.5):
    model.train()
    epoch_loss = 0
    for src, tgt in tqdm(loader):
        src = src.to(DEVICE)
        tgt = tgt.to(DEVICE)
        optimizer.zero_grad()
        output      = model(src, tgt, teacher_forcing_ratio=teacher_forcing)
        output_flat = output[1:].reshape(-1, output.shape[-1])
        tgt_flat    = tgt[1:].reshape(-1)
        loss = criterion(output_flat, tgt_flat)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(loader)


def evaluate(model, loader, criterion):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for src, tgt in tqdm(loader):
            src = src.to(DEVICE)
            tgt = tgt.to(DEVICE)
            output      = model(src, tgt, teacher_forcing_ratio=0)
            output_flat = output[1:].reshape(-1, output.shape[-1])
            tgt_flat    = tgt[1:].reshape(-1)
            loss = criterion(output_flat, tgt_flat)
            epoch_loss += loss.item()
    return epoch_loss / len(loader)


def plot_losses(train_losses, val_losses, save_path='assets/loss_curve.png'):
    import os; os.makedirs('assets', exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)
    axes[0].plot(epochs, train_losses, 'b-o', label='Train')
    axes[0].plot(epochs, val_losses,   'r-o', label='Val')
    axes[0].set(title='Loss', xlabel='Epoch', ylabel='CE Loss')
    axes[0].legend()
    axes[1].plot(epochs, [math.exp(l) for l in val_losses], 'g-o')
    axes[1].set(title='Val Perplexity', xlabel='Epoch', ylabel='PPL')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def main():
    set_seed(SEED)

    from config import DATA_DIR
    import os
    train_pairs = load_pairs(
        os.path.join(DATA_DIR, 'train.en.txt'),
        os.path.join(DATA_DIR, 'train.vi.txt')
    )
    train_data = preprocess_pairs(train_pairs)

    src_vocab = Vocabulary('English')
    tgt_vocab = Vocabulary('Vietnamese')
    src_vocab.build([en for en, vi in train_data], min_freq=2)
    tgt_vocab.build([vi for en, vi in train_data], min_freq=2)

    _, (train_loader, val_loader, _), _ = build_dataloaders(src_vocab, tgt_vocab)

    model = build_model(src_vocab, tgt_vocab, DEVICE,
                        EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {total_params:,}')

    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)

    best_val_loss = float('inf')
    train_losses, val_losses = [], []

    for epoch in range(1, NUM_EPOCHS + 1):
        start_time = time.time()
        tf_ratio   = max(0.2, 0.8 - (epoch - 1) * 0.03)

        train_loss = train_epoch(model, train_loader, optimizer, criterion, CLIP_GRAD, tf_ratio)
        val_loss   = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        elapsed = time.time() - start_time

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_PATH)

        print(
            f'Epoch {epoch:2d}/{NUM_EPOCHS} | '
            f'Time: {elapsed:.1f}s | '
            f'TF: {tf_ratio:.2f} | '
            f'Train Loss: {train_loss:.3f} (PPL: {math.exp(train_loss):.1f}) | '
            f'Val Loss: {val_loss:.3f} (PPL: {math.exp(val_loss):.1f})'
            + (' | saved best model' if is_best else '')
        )

    plot_losses(train_losses, val_losses)


if __name__ == '__main__':
    main()
