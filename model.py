import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from vocabulary import Vocabulary


class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=False
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.gru(embedded)
        return outputs, hidden


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim, attn_dim=None):
        super().__init__()
        if attn_dim is None:
            attn_dim = hidden_dim
        self.W_dec = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.W_enc = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.V     = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs):
        src_len    = encoder_outputs.size(0)
        dec_hidden_expanded = decoder_hidden.unsqueeze(1).expand(-1, src_len, -1)
        enc_out    = encoder_outputs.permute(1, 0, 2)
        energy     = self.V(torch.tanh(self.W_dec(dec_hidden_expanded) + self.W_enc(enc_out)))
        energy     = energy.squeeze(2)
        attn_weights = F.softmax(energy, dim=1)
        context    = torch.bmm(attn_weights.unsqueeze(1), enc_out).squeeze(1)
        return context, attn_weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = BahdanauAttention(hidden_dim)
        self.gru = nn.GRU(
            input_size=embed_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=False
        )
        self.fc_out  = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token, decoder_hidden, encoder_outputs):
        tgt_token = tgt_token.unsqueeze(0)
        embedded  = self.dropout(self.embedding(tgt_token))
        last_hidden = decoder_hidden[-1]
        context, attn_weights = self.attention(last_hidden, encoder_outputs)
        context_expanded = context.unsqueeze(0)
        gru_input = torch.cat([embedded, context_expanded], dim=2)
        output, hidden = self.gru(gru_input, decoder_hidden)
        prediction = self.fc_out(output.squeeze(0))
        return prediction, hidden, attn_weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, tgt_vocab: Vocabulary, device):
        super().__init__()
        self.encoder   = encoder
        self.decoder   = decoder
        self.tgt_vocab = tgt_vocab
        self.device    = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        tgt_len, batch_size = tgt.shape
        tgt_vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(tgt_len, batch_size, tgt_vocab_size).to(self.device)

        encoder_outputs, hidden = self.encoder(src)
        decoder_input = tgt[0, :]

        for t in range(1, tgt_len):
            prediction, hidden, _ = self.decoder(decoder_input, hidden, encoder_outputs)
            outputs[t] = prediction
            use_teacher_forcing = random.random() < teacher_forcing_ratio
            decoder_input = tgt[t] if use_teacher_forcing else prediction.argmax(1)

        return outputs


def build_model(src_vocab: Vocabulary, tgt_vocab: Vocabulary, device,
                embed_dim=256, hidden_dim=512, num_layers=2, dropout=0.3) -> Seq2Seq:
    encoder = Encoder(src_vocab.vocab_size, embed_dim, hidden_dim, num_layers, dropout)
    decoder = Decoder(tgt_vocab.vocab_size, embed_dim, hidden_dim, num_layers, dropout)
    model   = Seq2Seq(encoder, decoder, tgt_vocab, device).to(device)

    def init_weights(m):
        for name, param in m.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'bias' in name:
                nn.init.constant_(param.data, 0)

    model.apply(init_weights)
    return model
