import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from config import DATA_DIR, MAX_LEN, BATCH_SIZE
from vocabulary import normalize_en, normalize_vi, tokenize, Vocabulary


def load_pairs(en_path, vi_path):
    with open(en_path, 'r', encoding='utf-8') as f:
        en_lines = f.read().strip().split('\n')
    with open(vi_path, 'r', encoding='utf-8') as f:
        vi_lines = f.read().strip().split('\n')
    return list(zip(en_lines, vi_lines))


def preprocess_pairs(pairs, max_len=MAX_LEN):
    processed = []
    for en, vi in pairs:
        en_tok = tokenize(normalize_en(en))
        vi_tok = tokenize(normalize_vi(vi))
        if 1 <= len(en_tok) <= max_len and 1 <= len(vi_tok) <= max_len:
            processed.append((en_tok, vi_tok))
    return processed


class TranslationDataset(Dataset):
    def __init__(self, data, src_vocab: Vocabulary, tgt_vocab: Vocabulary):
        self.data      = data
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        en_tokens, vi_tokens = self.data[idx]
        src = torch.tensor(
            self.src_vocab.encode(en_tokens, add_sos=False, add_eos=True),
            dtype=torch.long
        )
        tgt = torch.tensor(
            self.tgt_vocab.encode(vi_tokens, add_sos=True, add_eos=True),
            dtype=torch.long
        )
        return src, tgt


def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_batch = pad_sequence(src_batch, padding_value=0, batch_first=False)
    tgt_batch = pad_sequence(tgt_batch, padding_value=0, batch_first=False)
    return src_batch, tgt_batch


def build_dataloaders(src_vocab: Vocabulary, tgt_vocab: Vocabulary):
    train_pairs = load_pairs(
        os.path.join(DATA_DIR, 'train.en.txt'),
        os.path.join(DATA_DIR, 'train.vi.txt')
    )
    val_pairs = load_pairs(
        os.path.join(DATA_DIR, 'tst2012.en.txt'),
        os.path.join(DATA_DIR, 'tst2012.vi.txt')
    )
    test_pairs = load_pairs(
        os.path.join(DATA_DIR, 'tst2013.en.txt'),
        os.path.join(DATA_DIR, 'tst2013.vi.txt')
    )

    train_data = preprocess_pairs(train_pairs)
    val_data   = preprocess_pairs(val_pairs)
    test_data  = preprocess_pairs(test_pairs)

    train_dataset = TranslationDataset(train_data, src_vocab, tgt_vocab)
    val_dataset   = TranslationDataset(val_data,   src_vocab, tgt_vocab)
    test_dataset  = TranslationDataset(test_data,  src_vocab, tgt_vocab)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn)

    return (train_dataset, val_dataset, test_dataset), (train_loader, val_loader, test_loader), train_data
