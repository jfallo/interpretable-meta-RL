import os

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from agents.DisRNN import MyDisRNN
from agents.DisLRU import MyDisLRU


def format_matrix(M, name, row_prefix= 'rule', col_prefix= 'dim'):
    M = np.atleast_2d(M)
    n_rows, n_cols = M.shape

    header = len(row_prefix) * ' ' + '     ' + ' '.join(f'{col_prefix}{j:>2}' for j in range(n_cols))
    lines = [f'{name}:', header]
    for i, row in enumerate(M):
        row_str = ' '.join(f'{v:5.2f}' for v in row)
        lines.append(f'{row_prefix}{i:>2} | {row_str}')
    
    return '\n'.join(lines)


# experiment helpers
def sample_independent(batch_size, num_arms, device, generator= None):
    return torch.rand(batch_size, num_arms, device= device, generator= generator)

def sample_dependent(batch_size, num_arms, device, generator= None):
    p1 = torch.rand(batch_size, device= device, generator= generator)
    return torch.stack([p1, 1-p1], dim= 1)

def _sample_two_arms(low, high, batch_size, device, generator):
    p1 = torch.where(torch.rand(batch_size, device= device, generator= generator) < 0.5,
                     torch.full((batch_size,), low,  device= device),
                     torch.full((batch_size,), high, device= device))
    return torch.stack([p1, 1-p1], dim= 1)

def sample_dependent_hard(batch_size, num_arms, device, generator= None):
    return _sample_two_arms(0.4, 0.6, batch_size, device, generator)

def sample_dependent_medium(batch_size, num_arms, device, generator= None):
    return _sample_two_arms(0.25, 0.75, batch_size, device, generator)

def sample_dependent_easy(batch_size, num_arms, device, generator= None):
    return _sample_two_arms(0.1, 0.9, batch_size, device, generator)


def model_constructor(model_name, config, device, training= False, lr= None):
    input_size = config['input_size'][model_name]
    hidden_size = config['hidden_size'][model_name]
    output_size = config['output_size'][model_name]
    if model_name == 'DisRNN':
        model = MyDisRNN(hidden_size, input_size, output_size).to(device)
        actor_parameters = list(model.parameters())
    elif model_name == 'DisLRU':
        model = MyDisLRU(hidden_size, input_size, output_size, config['R']).to(device)
        actor_parameters = list(model.parameters())
    elif model_name == 'LSTM':
        model = nn.LSTM(input_size, hidden_size).to(device)
        readout = nn.Linear(hidden_size, output_size).to(device)
        actor_parameters = list(model.parameters()) + list(readout.parameters())

    model_dict = {'name': model_name,
                  'input_size': input_size,
                  'hidden_size': hidden_size,
                  'output_size': output_size,
                  'model': model}
    if model_name == 'LSTM':
        model_dict['readout'] = readout

    if training:
        critic = nn.Sequential(
            nn.Linear(hidden_size + 1, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        ) .to(device)
        critic_parameters = list(critic.parameters())
        parameters = actor_parameters + critic_parameters
        optimizer = torch.optim.Adam(parameters, lr= lr)
        training_eps = config['training_eps'][model_name]

        model_dict['critic'] = critic
        model_dict['actor_parameters'] = actor_parameters
        model_dict['critic_parameters'] = critic_parameters
        model_dict['parameters'] = parameters
        model_dict['optimizer'] = optimizer
        model_dict['training_eps'] = training_eps
        if model_name in {'DisRNN', 'DisLRU'}:
            model_dict['bottlenecks'] = ['h', 'x', 'z']
            model_dict['beta'] = config['beta'][model_name]
            
    return model_dict


# training helpers
def smooth(x, window= 200):
    x = np.asarray(x)
    return x if len(x) < window else np.convolve(x, np.ones(window)/window, mode= 'valid')


def plot_regret_histories(regret_histories, figs_dir, colors):
    plt.figure(figsize= (8,5))
    for model, history in regret_histories.items():
        plt.plot(smooth(history), label= model, color= colors[model])
    plt.xlabel('Episode')
    plt.ylabel('Regret')
    plt.title('Model Training Regret')
    plt.legend()
    plt.grid()
    plt.savefig(figs_dir + 'training_regret.png')
    plt.close()


def _display_param(val, name, model, bottleneck):
    arr = val.detach().cpu().numpy()
    if arr.ndim == 3:
        for r, A in enumerate(arr):
            print(format_matrix(A, f'{name} (recurrence {r})', row_prefix= 'lat', col_prefix= 'obs'))
    elif arr.ndim == 2 and model == 'DisLRU':
        print(format_matrix(arr, name, row_prefix= 'rec', col_prefix= 'lat'))
    else:
        print(format_matrix(arr, name, row_prefix= 'lat', col_prefix= 'obs' if bottleneck == 'x' else 'lat'))

def print_bottleneck_parameters(model):
    with torch.no_grad():
        print()
        print(model['name'])
        print()
        for bottleneck in model['bottlenecks']:
            m = torch.sigmoid(getattr(model['model'], f'logit_M_{bottleneck}'))
            sigma = torch.exp(getattr(model['model'], f'log_sigma_{bottleneck}'))
            for name, val in ((f'M_{bottleneck}', m),
                              (f'sigma_{bottleneck}', sigma),
                              (f'M_{bottleneck}/sigma_{bottleneck}', m / sigma)):
                _display_param(val, name, model['name'], bottleneck)
                print()
        print()


def load_checkpoint(checkpoint, models):
    ep = checkpoint['ep']
    regret_histories = checkpoint['regret_histories']
    for model in models:
        models[model]['model'].load_state_dict(checkpoint[f'{model}_state_dict'])
        models[model]['critic'].load_state_dict(checkpoint[f'{model}_critic_state_dict'])
        models[model]['optimizer'].load_state_dict(checkpoint[f'{model}_optimizer_state_dict'])
        if 'readout' in models[model]:
            models[model]['readout'].load_state_dict(checkpoint[f'{model}_readout_state_dict'])

    return ep, regret_histories, models


def build_checkpoint(ep, regret_histories, models):
    checkpoint = {'ep': ep, 
                  'regret_histories': regret_histories}
    for model in models:
        checkpoint[f'{model}_state_dict'] = models[model]['model'].state_dict()
        checkpoint[f'{model}_critic_state_dict'] = models[model]['critic'].state_dict()
        checkpoint[f'{model}_optimizer_state_dict'] = models[model]['optimizer'].state_dict()
        if 'readout' in models[model]:
            checkpoint[f'{model}_readout_state_dict'] = models[model]['readout'].state_dict()
    
    return checkpoint


# testing helpers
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

def plot_agent(data, T, color, linestyle, label, plot_std= False):
    mean = np.stack(data).mean(axis= 0)
    plt.plot(mean, color= color, linestyle= linestyle, label= label)
    if plot_std:
        std = np.stack(data).std(axis= 0, ddof= 1)
        plt.fill_between(range(T), mean - std, mean + std, alpha= 0.1, color= color, linestyle= linestyle)


def optimal_arm_rate(regrets):
    return (regrets == 0).mean(axis= 0)
