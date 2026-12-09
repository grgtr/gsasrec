"""Stage 2: one run with protocol v2.  python train_exp.py --name NAME --set loss='gbce' negs_per_pos=4 seed=1"""
from argparse import ArgumentParser

from training2 import train2
from utils import apply_overrides, load_config

parser = ArgumentParser()
parser.add_argument('--config', type=str, default='config_ml1m.py')
parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help="override config values")
parser.add_argument('--out-dir', type=str, default='exp2')
parser.add_argument('--name', type=str, default=None)
args = parser.parse_args()

config = apply_overrides(load_config(args.config), args.set)
train2(config, args.out_dir, args.name)
