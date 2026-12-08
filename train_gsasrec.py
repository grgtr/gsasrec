from argparse import ArgumentParser

from training import train
from utils import apply_overrides, load_config

parser = ArgumentParser()
parser.add_argument('--config', type=str, default='config_ml1m.py')
parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE',
                    help="override config values, e.g. --set negs_per_pos=16 gbce_t=0.5 loss=ssm seed=2")
parser.add_argument('--out-dir', type=str, default='runs')
parser.add_argument('--name', type=str, default=None, help="run name (default: derived from the config)")
args = parser.parse_args()

config = apply_overrides(load_config(args.config), args.set)
train(config, args.out_dir, args.name)
