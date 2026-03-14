import torch

SEED = 42

DATA_DIR = "/kaggle/input/datasets/tuannguyenvananh/iwslt15-englishvietnamese/IWSLT'15 en-vi"

MAX_LEN   = 30
BATCH_SIZE = 128

EMBED_DIM     = 256
HIDDEN_DIM    = 512
NUM_LAYERS    = 2
DROPOUT       = 0.3
LEARNING_RATE = 0.001
NUM_EPOCHS    = 20
CLIP_GRAD     = 1.0

CHECKPOINT_PATH = 'best_model.pt'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
