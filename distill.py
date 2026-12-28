import random

import torch
from torch.nn.functional import kl_div, log_softmax

BATCH = 16
ACCUM = 16
REPLAY = 8  # replay examples per batch, once the buffer is full
BUFFER = 1000
LR = 5e-5
MAX_GRAD_NORM = 1.0
MAX_PROMPT_LEN = 8192
MAX_COMPLETION_LEN = 2048


def pad(seqs, value):
    n = max(len(s) for s in seqs)
    # left padding, so completions are aligned at the end
    return torch.tensor([[value] * (n - len(s)) + s for s in seqs], dtype=torch.long)


class Distiller:
    def __init__(self, student, train=True):
        self.student = student
        self.train = train
        self.buffer = []
        self.seen = 0
        self.batch = []
        self.steps = 0
        if train:
            self.ref = student.frozen()
            self.opt = torch.optim.AdamW(student.model.parameters(), lr=LR, betas=(0.9, 0.999), weight_decay=0.0)

    def window(self):
        # without training the student never changes, so more queries can be answered ahead
        if not self.train:
            return 256
        # number of new examples per step
        return BATCH if len(self.buffer) < BUFFER else BATCH - REPLAY

    def add(self, inst, completion):
        # returns whether a training step ran
        if not self.train:
            return False
        ex = (inst, completion)
        self.batch.append(ex)
        # reservoir sampling
        if self.seen < BUFFER:
            self.buffer.append(ex)
        else:
            j = random.randint(0, self.seen)
            if j < BUFFER:
                self.buffer[j] = ex
        self.seen += 1
        new = self.window()
        if len(self.batch) < new:
            return False
        replay = random.sample(self.buffer, REPLAY) if new < BATCH else []
        self.step(replay + self.batch[-new:])
        self.batch = []
        return True

    def completions(self, exs):
        # regenerate empty student outputs
        out = [text for _, text in exs]
        empty = [i for i, text in enumerate(out) if not text]
        if empty:
            fresh = self.student.rollout([self.student.prompt(exs[i][0]["msgs"]) for i in empty], MAX_COMPLETION_LEN)
            for i, text in zip(empty, fresh):
                if not text:
                    raise RuntimeError(f"empty completion for {exs[i][0]['id']}")
                out[i] = text
        return out

    def ids(self, msgs):
        return self.student.tok(self.student.prompt(msgs), add_special_tokens=False)["input_ids"][-MAX_PROMPT_LEN:]

    def step(self, exs):
        tok, model = self.student.tok, self.student.model
        dev = model.device
        s_ids, t_ids, mask = [], [], []
        for (inst, _), text in zip(exs, self.completions(exs)):
            c = tok(text, add_special_tokens=False)["input_ids"][:MAX_COMPLETION_LEN]
            p, t = self.ids(inst["msgs"]), self.ids(inst["teacher_msgs"])
            s_ids.append(p + c)
            t_ids.append(t + c)
            mask.append([0] * len(p) + [1] * len(c))
        s_att = pad([[1] * len(s) for s in s_ids], 0).to(dev)
        t_att = pad([[1] * len(t) for t in t_ids], 0).to(dev)
        s_ids, t_ids, mask = pad(s_ids, tok.pad_token_id).to(dev), pad(t_ids, tok.pad_token_id).to(dev), pad(mask, 0).to(dev)
        model.train()
        total = 0.0
        size = BATCH // ACCUM
        for i in range(0, len(exs), size):
            j = slice(i, i + size)
            keep = int(mask[j].sum(dim=1).max().item())
            if keep <= 0:
                continue
            s = model(input_ids=s_ids[j], attention_mask=s_att[j], use_cache=False).logits[:, :-1, :][:, -keep:, :]
            s = log_softmax(s.float(), dim=-1)
            with torch.no_grad():
                t = self.ref(input_ids=t_ids[j], attention_mask=t_att[j], use_cache=False).logits[:, :-1, :][:, -keep:, :]
                t = log_softmax(t.float(), dim=-1)
            m = mask[j][:, -keep:]
            kl = kl_div(s, t, reduction="none", log_target=True).sum(-1)
            loss = ((kl * m).sum(-1) / m.sum(-1).clamp(min=1.0)).mean() / ACCUM
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        self.opt.step()
        model.zero_grad()
        self.steps += 1
        self.student.sync()
        if self.steps <= 3 or self.steps % 10 == 0:
            print(f"step {self.steps} loss {total:.4f} grad_norm {float(norm):.4f}", flush=True)
