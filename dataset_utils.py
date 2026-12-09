"""Dataset loading. All sequences live on the GPU as dense tensors: ML-1M is tiny, so no DataLoader is needed.

Items are numbered 1..num_items, `num_items + 1` is the padding value (as in the original gSASRec-pytorch).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import torch

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"


def dataset_dir(dataset_name: str) -> Path:
    return DATASETS_DIR / dataset_name


def get_num_items(dataset_name: str) -> int:
    with open(dataset_dir(dataset_name) / "dataset_stats.json") as f:
        return json.load(f)["num_items"]


def get_padding_value(dataset_name: str) -> int:
    return get_num_items(dataset_name) + 1


def read_sequences(path):
    with open(path) as f:
        return [list(map(int, line.split())) for line in f if line.strip()]


def left_pad(sequences, length, pad_value) -> torch.Tensor:
    """Keeps the last `length` items of each sequence and pads from the left."""
    out = torch.full((len(sequences), length), pad_value, dtype=torch.long)
    for i, seq in enumerate(sequences):
        seq = seq[-length:]
        if seq:
            out[i, length - len(seq):] = torch.tensor(seq, dtype=torch.long)
    return out


def load_train(dataset_name: str, max_length: int) -> torch.Tensor:
    """[num_users, max_length + 1] left-padded train sequences (+1 because of the input/label shift)."""
    seqs = read_sequences(dataset_dir(dataset_name) / "train" / "input.txt")
    return left_pad(seqs, max_length + 1, get_padding_value(dataset_name))


@dataclass
class EvalData:
    inputs: torch.Tensor   # [N, max_length] last items of the history, left-padded
    rated: torch.Tensor    # [N, M] FULL history of each user (0-padded), used to filter already seen items
    targets: torch.Tensor  # [N] next item

    def to(self, device):
        return EvalData(self.inputs.to(device), self.rated.to(device), self.targets.to(device))

    def __len__(self):
        return self.inputs.size(0)


def load_eval(dataset_name: str, part: str, max_length: int) -> EvalData:
    assert part in ("val", "test")
    d = dataset_dir(dataset_name) / part
    seqs = read_sequences(d / "input.txt")
    targets = [seq[0] for seq in read_sequences(d / "output.txt")]
    inputs = left_pad(seqs, max_length, get_padding_value(dataset_name))
    rated = left_pad(seqs, max(len(s) for s in seqs), 0)  # padding value 0 is never a valid item
    return EvalData(inputs, rated, torch.tensor(targets, dtype=torch.long))


def load_val_all(dataset_name: str, max_length: int) -> EvalData:
    """Validation on ALL users (stage 2): input = the test input without its last item, target = that last item.

    The target is never in the training data: train = seq[:-2] (seq[:-3] for the 512 official validation users) and the
    target is seq[-2]. For the official validation users this is exactly the official validation example.
    """
    seqs = [s[:-1] for s in read_sequences(dataset_dir(dataset_name) / "test" / "input.txt")]
    full = read_sequences(dataset_dir(dataset_name) / "test" / "input.txt")
    targets = [s[-1] for s in full]
    inputs = left_pad(seqs, max_length, get_padding_value(dataset_name))
    rated = left_pad(seqs, max(len(s) for s in seqs), 0)
    return EvalData(inputs, rated, torch.tensor(targets, dtype=torch.long))
