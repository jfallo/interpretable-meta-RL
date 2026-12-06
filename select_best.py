import os
from collections import defaultdict

import numpy as np
import torch

from config import exps
from helpers import model_constructor


def get_subdirs(cur):
    return sorted(sub for sub in os.listdir(cur) if os.path.isdir(os.path.join(cur, sub)))


def load_trained_model(config, model_name, checkpoint_path):
    device = config['env']['device']

    checkpoint = torch.load(checkpoint_path, map_location= device)
    model = model_constructor(model_name, config, device)
    model['model'].load_state_dict(checkpoint[f'{model_name}_state_dict'])
    if 'readout' in model:
        model['readout'].load_state_dict(checkpoint[f'{model_name}_readout_state_dict'])
    model['model'].eval()
    
    return model


def get_score(config, model, checkpoint_path, eval_eps, base_seed, batch_size= 500):
    torch.manual_seed(base_seed)

    env = config['env']['env'](config= config['env']['config'], 
                               device= config['env']['device'])
    env.set_batch_size(batch_size)
    env.build_models({model: load_trained_model(config, model, checkpoint_path)})

    cumulative_regrets = []
    with torch.no_grad():
        for batch in range(eval_eps // batch_size):
            env.reset([model], testing= False, task_seed= base_seed + batch)
            cumulative_regrets.append(env.eval_episode([model])[model].sum(0).cpu().numpy())
    
    return np.concatenate(cumulative_regrets).mean()


def select_best(config, checkpoints_dir, ep, eval_eps= 2000, base_seed= 6666):
    scores = defaultdict(dict)
    for model in config['models']:
        model_dir = os.path.join(checkpoints_dir, model)
        for run in get_subdirs(model_dir):
            run_dir = os.path.join(model_dir, run)
            for seed in get_subdirs(run_dir):
                seed_dir = os.path.join(run_dir, seed)
                checkpoint_path = os.path.join(seed_dir, f'checkpoint_ep{ep}.pt')
                if os.path.exists(checkpoint_path):
                    scores[(model, run)][seed] = get_score(config, model, checkpoint_path, eval_eps, base_seed)

    mean_scores = { key: np.mean(list(per_seed.values())) for key, per_seed in scores.items() }
    
    best_runs = {}
    for model in config['models']:
        ranked = sorted(((score, run) for (m, run), score in mean_scores.items() if m == model))
        for (score, run) in ranked:
            print(f"{model}, {run}: {score}")
        best_score, best_run = ranked[0]
        best_runs[model] = best_run
    
    return best_runs
