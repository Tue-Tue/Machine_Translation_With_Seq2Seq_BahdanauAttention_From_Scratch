# Machine Translation: Seq2Seq + Bahdanau Attention 

GRU-based Seq2Seq model + Bahdanau Attention built from scratch with PyTorch.  
Trained on the [IWSLT'15 English-Vietnamese](https://www.kaggle.com/datasets/tuannguyenvananh/iwslt15-englishvietnamese) dataset.

## Results

|| BLEU |
|-------|------|
| Val (tst2012) | 8.04 |
| Test (tst2013) | 9.59 |

## Training Loss

![Loss](loss.png)


## Architecture

- **Encoder**: 2-layer bidirectional GRU (hidden=512, embed=256)
- **Attention**: Bahdanau (additive) attention
- **Decoder**: 2-layer GRU with attention context at each step
- Teacher forcing

## Project Structure

```
├── config.py       
├── vocabulary.py    
├── dataset.py       
├── model.py         
├── train.py         
```

## Setup


Update `DATA_DIR` in `config.py` to point to your local dataset path.

## Training

```bash
python train.py
```
