import torch
import torch.nn as nn

from agents.helpers import build_update_MLPs, build_choice_MLP


class MyDisLRU(nn.Module):
    def __init__(self, m, n, q, R= 1):
        super().__init__()

        self.m = m
        self.n = n
        self.q = q
        self.R = R  # number of recurrences

        # build update MLPs and choice MLP
        self.gateMLPs = nn.ModuleList([build_update_MLPs(m, 1+n, 1) for _ in range(R)])
        self.driveMLPs = nn.ModuleList([build_update_MLPs(m, 1+n, 1) for _ in range(R)])
        self.choiceMLP = build_choice_MLP(m,q)
            
        # initialize bottleneck parameters
        self.logit_M_h = nn.Parameter(2 * torch.ones(R,m))
        self.log_sigma_h = nn.Parameter(-2 * torch.ones(R,m))

        self.logit_M_x = nn.Parameter(2 * torch.ones((R,m,n)))
        self.log_sigma_x = nn.Parameter(-2 * torch.ones((R,m,n)))

        self.logit_M_z = nn.Parameter(2 * torch.ones((m)))
        self.log_sigma_z = nn.Parameter(-2 * torch.ones(m))


    def bottleneck(self, x, m, sigma):
        if m.dim() == 1:
            noise = torch.randn_like(x) if self.training else torch.zeros_like(x)
            mean = m.unsqueeze(0) * x
            std = sigma.unsqueeze(0)
        else:
            shape = (m.shape[0], *x.shape)

            noise = torch.randn(shape, device= x.device) if self.training else torch.zeros(shape, device= x.device)
            mean = m.unsqueeze(1) * x.unsqueeze(0)
            std = sigma.unsqueeze(1)

        z = mean + std * noise
        kl = 0.5 * torch.sum(
            mean**2 + std**2 - torch.log(std**2 + 1e-8) - 1, 
            dim= -1
        )
        
        return z, kl

    def step(self, h, x, r):
        h_prev = h

        # bottlenecks for disentangled update rules
        M_h = torch.sigmoid(self.logit_M_h[r])
        sigma_h = torch.exp(self.log_sigma_h[r])
        h, kl_h = self.bottleneck(h, M_h, sigma_h)

        M_x = torch.sigmoid(self.logit_M_x[r])
        sigma_x = torch.exp(self.log_sigma_x[r])
        x, kl_x = self.bottleneck(x, M_x, sigma_x)

        # apply update MLPs
        hx = torch.cat([h.T.unsqueeze(-1), x], dim= -1)
        w = torch.sigmoid(self.gateMLPs[r](hx).squeeze(-1))
        u = self.driveMLPs[r](hx).squeeze(-1)
        z = (w * h_prev.T + u).T

        # bottlenecks for disentangled latents
        M_z = torch.sigmoid(self.logit_M_z)
        sigma_z = torch.exp(self.log_sigma_z)
        z, kl_z = self.bottleneck(z, M_z, sigma_z)

        kls = {
            'h': kl_h,
            'x': kl_x.sum(dim= 0),
            'z': kl_z
        }

        return z, kls


    def out(self, h):
        return self.choiceMLP(h)


    def forward(self, X):
        T, B, n = X.shape
        assert n == self.n

        latents = []
        bottleneck_losses = {'h': [], 'x': [], 'z': []}
        outputs = []
        
        h = torch.zeros(B, self.m, device= X.device)
        latents.append(h)
        for t in range(T):
            x = X[t]

            kl_totals = {
                'h': torch.zeros(B, device= X.device),
                'x': torch.zeros(B, device= X.device),
                'z': torch.zeros(B, device= X.device)
            }
            for r in range(self.R):
                h, kls = self.step(h, x, r)
                for key, val in kls.items():
                    kl_totals[key] += val
            
            latents.append(h)
            for key, val in kl_totals.items():
                bottleneck_losses[key].append(val)

            y = self.out(h)
            outputs.append(y)

        bottleneck_losses = {key: torch.stack(vals) for key, vals in bottleneck_losses.items()}

        return torch.stack(outputs), torch.stack(latents), bottleneck_losses
