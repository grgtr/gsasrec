import json
from argparse import ArgumentParser

import torch

from dataset_utils import load_eval
from eval_utils import compute_ranks, metrics_from_ranks
from utils import apply_overrides, build_model, get_device, load_config

parser = ArgumentParser()
parser.add_argument('--config', type=str, default='config_ml1m.py')
parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
parser.add_argument('--checkpoint', type=str, required=True)
parser.add_argument('--part', type=str, default='test', choices=['val', 'test'])
args = parser.parse_args()

config = apply_overrides(load_config(args.config), args.set)
device = get_device()
model = build_model(config).to(device)
model.load_state_dict(torch.load(args.checkpoint, map_location=device))
data = load_eval(config.dataset_name, args.part, config.sequence_length)
ranks = compute_ranks(model, data, config.eval_batch_size, device, config.filter_rated)
print(json.dumps(metrics_from_ranks(ranks, config.metrics)))
