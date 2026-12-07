import json

import torch
import numpy as np
import argparse, random, os

from config import exps
from train import train
from select_best import select_best
from test import test

torch.set_num_threads(1)


parser = argparse.ArgumentParser()
parser.add_argument('--seed', type= int, default= 42)
parser.add_argument('--exp', type= str, default= 'bandits/independent/standard')
parser.add_argument('--models', nargs= '+', default= None)
parser.add_argument('--train', action= 'store_true')
parser.add_argument('--training_eps', type= int, default= None)
parser.add_argument('--lr', type= float, default= None)
parser.add_argument('--gamma', type= float, default= None)
parser.add_argument('--R', type= int, default= None)
parser.add_argument('--resume', type= str, default= None)
parser.add_argument('--select_best', action= 'store_true')
parser.add_argument('--ep', type= int, default= 399999)
parser.add_argument('--eval_eps', type= int, default= 2000)
parser.add_argument('--eval_seed', type= int, default= 6666)
parser.add_argument('--test', action= 'store_true')
parser.add_argument('--test_seed', type= int, default= 1234)
args = parser.parse_args()

seed = args.seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# experiment setup
config = exps[args.exp]
device = config['env']['device']
if args.models:
    config['models'] = args.models


if args.train:
    if args.lr is not None:
        for model in config['models']:
            config['lr'][model] = args.lr
    if args.gamma is not None:
        for model in config['models']:
            config['gamma'][model] = args.gamma
    if args.R is not None:
        config['R'] = args.R
    if args.training_eps:
        for model in config['models']:
            config['training_eps'][model] = args.training_eps

    model_names = config['models']
    if 'DisLRU' in model_names and (args.R is not None and args.R != 1):
        model_names = [name for name in model_names if name != 'DisLRU'] + [f'DisLRU{args.R}']
    tag = os.path.join('_'.join(model_names), f'lr{config['lr'][model]}_gamma{config['gamma'][model]}')
    checkpoints_dir = f'checkpoints/{args.exp}/{tag}/seed{seed}/'
    resume = os.path.join(checkpoints_dir, args.resume) if args.resume else None
    figs_dir = f'figs/{args.exp}/{tag}/seed{seed}/'
    os.makedirs(checkpoints_dir, exist_ok= True)
    os.makedirs(figs_dir, exist_ok= True)

    print(f'Device: {device}')
    print(f"Beginning training for {config['name']} experiment, seed {seed}, models {config['models']}.")
    train(config, figs_dir, checkpoints_dir, resume)

if args.select_best:
    checkpoints_dir = f'checkpoints/{args.exp}/'
    os.makedirs(checkpoints_dir, exist_ok= True)

    best = select_best(config, checkpoints_dir, args.ep, eval_eps= args.eval_eps, base_seed= args.eval_seed)
    with open('winners.json', 'w') as f:
        json.dump({model: best[model]['run'] for model in best}, f, indent= 2)

if args.test:
    figs_dir = f'figs/{args.exp}/out/'
    os.makedirs(figs_dir, exist_ok= True)

    with open('winners.json') as f:
        winners = json.load(f)
    assert set(winners) == set(config['models'])
    checkpoints = {model: {f'seed{seed}': f'checkpoints/{args.exp}/{model}/{run}/seed{seed}/checkpoint_ep{args.ep}.pt'
                      for seed in [42]}
                   for model, run in winners.items()}
                   
    test(config, figs_dir, checkpoints, args.test_seed)
