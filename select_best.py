import os
from collections import defaultdict

import numpy as np
import torch

from config import exps
from helpers import model_constructor, get_subdirs, load_trained_model


def get_score(config, model, checkpoint_path, eval_eps, base_seed, batch_size= 500):
    torch.manual_seed(base_seed)

    env = config['env']['env'](config= config['env']['config'], 
                               device= config['env']['device'])
    env.set_batch_size(batch_size)
    env.build_models({model: load_trained_model(config, model, checkpoint_path)})

    cumulative_regrets = []
    with torch.no_grad():
        for batch in range(eval_eps // batch_size):
            env.reset([model], task_seed= base_seed + batch)
            cumulative_regrets.append(env.eval_episode([model])[model].sum(0).cpu().numpy())
    
    return np.concatenate(cumulative_regrets).mean()


def select_best(config, checkpoints_dir, ep, eval_eps= 2000, base_seed= 6666, tie_tol= 0.1):
    scores = defaultdict(dict)
    paths = defaultdict(dict)
    for model in config['models']:
        model_dir = os.path.join(checkpoints_dir, model)
        for run in get_subdirs(model_dir):
            run_dir = os.path.join(model_dir, run)
            for seed in get_subdirs(run_dir):
                seed_dir = os.path.join(run_dir, seed)
                checkpoint_path = os.path.join(seed_dir, f'checkpoint_ep{ep}.pt')
                if os.path.exists(checkpoint_path):
                    scores[(model, run)][seed] = get_score(config, model, checkpoint_path, eval_eps, base_seed)
                    paths[(model, run)][seed] = checkpoint_path

    mean_scores = { key: np.mean(list(per_seed.values())) for key, per_seed in scores.items() }
    
    best = {}
    for model in config['models']:
        ranked = sorted(((score, run) for (m, run), score in mean_scores.items() if m == model))
        if not ranked:
            print(f'No checkpoints found for {model}.')
            continue

        best_score, best_run = ranked[0]
        print(f'\n{model}')
        for score, run in ranked:
            n = len(scores[(model, run)])
            tie = '   <-- tie' if run != best_run and score - best_score < tie_tol else ''
            print(f'  {run:22s} {score:.3f}  ({n} seeds){tie}')
        
        per_seed = scores[(model, best_run)]
        best[model] = {
            'run': best_run,
            'score': best_score,
            'paths': paths[(model, best_run)],
            'best_seed_path': paths[(model, best_run)][min(per_seed, key= per_seed.get)],
        }
    
    return best
