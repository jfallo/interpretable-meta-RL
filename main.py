import torch
import numpy as np
import argparse, random, os

from config import exps
from train import train
from select_best import select_best

torch.set_num_threads(1)


parser = argparse.ArgumentParser()
parser.add_argument('--seed', type= int, default= 42)
parser.add_argument('--exp', type= str, default= 'bandits/independent/standard')
parser.add_argument('--models', nargs= '+', default= None)
parser.add_argument('--train', action= 'store_true')
parser.add_argument('--training_eps', type= int, default= None)
parser.add_argument('--lr', type= float, default= None)
parser.add_argument('--gamma', type= float, default= None)
parser.add_argument('--resume', type= str, default= None)
parser.add_argument('--select_best', action= 'store_true')
parser.add_argument('--ep', type= int, default= 199999)
parser.add_argument('--eval_eps', type= int, default= 2000)
parser.add_argument('--base_seed', type= int, default= 6666)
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
    if args.training_eps:
        for model in config['models']:
            config['training_eps'][model] = args.training_eps

    tag = os.path.join('_'.join(config['models']), f'lr{args.lr}_gamma{args.gamma}')
    checkpoints_dir = f'checkpoints/{args.exp}/{tag}/seed{seed}/'
    figs_dir = f'figs/{args.exp}/{tag}/seed{seed}/'
    os.makedirs(checkpoints_dir, exist_ok= True)
    os.makedirs(figs_dir, exist_ok= True)

    print(f'Device: {device}')
    print(f"Beginning training for {config['name']} experiment, seed {seed}, models {config['models']}.")
    train(config, figs_dir, checkpoints_dir, resume= args.resume)

if args.select_best:
    checkpoints_dir = f'checkpoints/{args.exp}/'
    os.makedirs(checkpoints_dir, exist_ok= True)

    best = select_best(config, checkpoints_dir, args.ep, eval_eps= args.eval_eps, base_seed= args.base_seed)
    print(best)