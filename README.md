# English → Vietnamese Seq2Seq with Bahdanau Attention

GRU-based Seq2Seq model with **Bahdanau Attention** built from scratch with PyTorch.  
Trained on the [IWSLT'15 English-Vietnamese](https://www.kaggle.com/datasets/tuannguyenvananh/iwslt15-englishvietnamese) dataset.

## Results

| Split | BLEU |
|-------|------|
| Val (tst2012) | *fill in* |
| Test (tst2013) | *fill in* |

## Training Curves

![Loss Curve](assets/loss_curve.png)

## Attention Visualization

![Attention Heatmap](assets/attention_heatmap.png)

## Architecture

- **Encoder**: 2-layer bidirectional GRU (hidden=512, embed=256)
- **Attention**: Bahdanau (additive) attention
- **Decoder**: 2-layer GRU with attention context at each step
- Teacher forcing with linear decay (0.8 → 0.2 over epochs)
- ReduceLROnPlateau scheduler

## Project Structure

```
├── config.py        # Hyperparameters & paths
├── vocabulary.py    # Normalization, tokenizer & Vocabulary class
├── dataset.py       # TranslationDataset & DataLoaders
├── model.py         # Encoder, BahdanauAttention, Decoder, Seq2Seq
├── train.py         # Training loop + loss plot
├── evaluate.py      # BLEU scoring + attention heatmap
├── translate.py     # Interactive inference demo
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Update `DATA_DIR` in `config.py` to point to your local dataset path.

## Training

```bash
python train.py
```

## Evaluation

```bash
python -c "
from evaluate import run_evaluation
# load model, vocabs, datasets first...
run_evaluation(model, val_dataset, test_dataset, src_vocab, tgt_vocab)
"
```

## Inference

```bash
python translate.py
```
