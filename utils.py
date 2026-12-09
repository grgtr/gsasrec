import ast
import importlib.util

import torch

from config import GSASRecExperimentConfig
from dataset_utils import get_num_items
from gsasrec import GSASRec


def load_config(config_file: str) -> GSASRecExperimentConfig:
    spec = importlib.util.spec_from_file_location("config_module", config_file)
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)
    return config_module.config


def apply_overrides(config: GSASRecExperimentConfig, overrides) -> GSASRecExperimentConfig:
    """overrides: iterable of 'key=value' strings, the value is parsed as a python literal (or kept as a string)."""
    for item in overrides or []:
        key, value = item.split('=', 1)
        assert hasattr(config, key), f"unknown config parameter {key}"
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        setattr(config, key, value)
    return config


def build_model(config: GSASRecExperimentConfig):
    num_items = get_num_items(config.dataset_name)
    # NB: the original gSASRec-pytorch did not pass reuse_item_embeddings here, so the option was silently ignored
    model = GSASRec(num_items, sequence_length=config.sequence_length, embedding_dim=config.embedding_dim,
                    num_heads=config.num_heads, num_blocks=config.num_blocks, dropout_rate=config.dropout_rate,
                    reuse_item_embeddings=config.reuse_item_embeddings,
                    fast_attention=getattr(config, 'fast_attention', False))
    return model


def get_device():
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"
    return device
