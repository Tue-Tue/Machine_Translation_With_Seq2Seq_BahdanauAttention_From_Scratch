import re
from collections import Counter


def normalize_en(text):
    text = text.lower().strip()
    text = re.sub(r"([.!?,;:])", r" \1 ", text)
    text = re.sub(r"[^a-z0-9.!?,;:'\"\-]", " ", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalize_vi(text):
    text = text.strip()
    text = re.sub(r"([.!?,;:])", r" \1 ", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    return text.split()


class Vocabulary:
    PAD_TOKEN = '<PAD>'
    SOS_TOKEN = '<SOS>'
    EOS_TOKEN = '<EOS>'
    UNK_TOKEN = '<UNK>'

    def __init__(self, name):
        self.name = name
        self.word2idx = {
            self.PAD_TOKEN: 0,
            self.SOS_TOKEN: 1,
            self.EOS_TOKEN: 2,
            self.UNK_TOKEN: 3,
        }
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.word_count = Counter()

    def build(self, sentences, min_freq=2):
        for tokens in sentences:
            self.word_count.update(tokens)
        for word, count in self.word_count.items():
            if count >= min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, tokens, add_sos=False, add_eos=True):
        unk_idx = self.word2idx[self.UNK_TOKEN]
        ids = [self.word2idx.get(t, unk_idx) for t in tokens]
        if add_sos:
            ids = [self.word2idx[self.SOS_TOKEN]] + ids
        if add_eos:
            ids = ids + [self.word2idx[self.EOS_TOKEN]]
        return ids

    def decode(self, indices, skip_special=True):
        special = {self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN}
        words = []
        for idx in indices:
            word = self.idx2word.get(idx, self.UNK_TOKEN)
            if word == self.EOS_TOKEN:
                break
            if skip_special and word in special:
                continue
            words.append(word)
        return ' '.join(words)

    @property
    def vocab_size(self):
        return len(self.word2idx)

    @property
    def pad_idx(self):
        return self.word2idx[self.PAD_TOKEN]

    @property
    def sos_idx(self):
        return self.word2idx[self.SOS_TOKEN]

    @property
    def eos_idx(self):
        return self.word2idx[self.EOS_TOKEN]
