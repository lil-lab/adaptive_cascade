import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import beta


class LinUCB:
    needs = "feature"
    alpha = 0.5
    reg = 0.01

    def __init__(self, dim, device, tau, disable_no_tc=False):
        if not 0.0 < tau < 1.0:
            raise ValueError(f"tau must be in (0, 1), got {tau}")
        self.device = device
        self.tau = tau
        self.A = self.reg * torch.eye(dim, device=device)
        self.b = torch.zeros((dim, 1), device=device)
        # by default the UCB of not calling the teacher is fixed at 0; disable_no_tc gives vanilla LinUCB
        self.A_no_tc = self.A.clone() if disable_no_tc else None

    def unit(self, x):
        return F.normalize(x.to(device=self.device, dtype=torch.float32).reshape(-1), dim=0).reshape(-1, 1)

    def bonus(self, A, x):
        return self.alpha * float(torch.sqrt(x.T @ torch.linalg.solve(A, x)).item())

    def decide(self, x):
        x = self.unit(x)
        mean = float((torch.linalg.solve(self.A, self.b).T @ x).item())
        tc = mean + self.bonus(self.A, x)
        # not calling always gets reward 0, so its mean is 0
        no_tc = 0.0 if self.A_no_tc is None else self.bonus(self.A_no_tc, x)
        return tc >= no_tc

    def update(self, x, call, agree):
        x = self.unit(x)
        if not call:
            if self.A_no_tc is not None:
                self.A_no_tc = self.A_no_tc + x @ x.T
            return
        r = -1.0 if agree else (1.0 - self.tau) / self.tau
        self.A = self.A + x @ x.T
        self.b = self.b + r * x


class MLP:
    needs = "feature"
    hidden = [256, 128]
    dropout = 0.1
    lr = 1e-5
    threshold = 0.5
    decay = 0.9  # decay of the random exploration rate
    decay_period = 16
    calibration = 0.4
    warmup = 32

    def __init__(self, dim, device, seed, mu):
        self.device = device
        self.mu = mu
        layers = []
        for h in self.hidden:
            layers += [nn.Linear(dim, h), nn.ReLU(), nn.Dropout(self.dropout)]
            dim = h
        layers += [nn.Linear(dim, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.rng = random.Random(seed)
        self.count = 0

    def out(self, x):
        return self.net(x.float().to(self.device).unsqueeze(0)).squeeze(-1)

    def decide(self, x):
        p = self.decay ** (self.count // self.decay_period)
        call = p >= 1.0 or self.rng.random() < p
        if not call:
            with torch.no_grad():
                self.net.eval()
                call = float(self.out(x)[0].item()) > self.threshold
        self.count += 1
        return call

    def update(self, x, call, agree):
        if not call or self.count <= self.warmup:
            return
        z = 0.0 if agree else 1.0
        target = torch.tensor([min(z + self.calibration, 1.0)], dtype=torch.float32, device=self.device)
        self.net.train()
        self.opt.zero_grad()
        nn.functional.mse_loss(self.out(x), target).backward()
        self.opt.step()
        self.opt.zero_grad()
        f = self.out(x)
        ((1.0 - f) * z + f * self.mu).mean().backward()
        self.opt.step()


class Conf:
    needs = "confidence"
    delta = 0.1
    cold_start = 500  # always call the teacher for the first 500 queries
    min_count = 30

    def __init__(self, risk):
        self.risk = risk
        self.count = 0
        self.samples = []
        self.threshold = None

    def decide(self, c):
        self.count += 1
        return self.threshold is None or c < self.threshold

    def update(self, c, call, agree):
        # the threshold is calibrated once, after the cold start
        if self.threshold is not None:
            return
        self.samples.append((float(c), 0 if agree else 1))
        if self.count >= self.cold_start:
            self.threshold = self.calibrate()

    def calibrate(self):
        # lower the threshold until the Clopper-Pearson upper bound on the disagreement rate exceeds risk
        best = 2.0  # if nothing passes, always call the teacher
        for i in range(1000):
            lam = round(0.999 - i * 0.001, 6)
            errors = [e for c, e in self.samples if c >= lam]
            n, k = len(errors), sum(errors)
            if n < self.min_count:
                continue
            if k >= n or float(beta.ppf(1.0 - self.delta, k + 1, n - k)) > self.risk:
                break
            best = lam
        return best
