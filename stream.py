import random
from string import Template

import prompts
from tasks import TASKS

S2_STAGE = 1300  # queries per stage of S2
S3_STAGE = 1825  # queries per stage of S3


def balanced(cfg, sizes, rng):
    idx = [i for i, n in enumerate(sizes) for _ in range(n)]
    rng.shuffle(idx)
    return idx


def abrupt_swap(cfg, sizes, rng):
    # each stage has one task
    return [cfg["tasks"].index(name) for name in cfg["stages"] for _ in range(S2_STAGE)]


def incremental(cfg, sizes, rng):
    idx = []
    for p in range(len(sizes) - 1):
        if p == 0:
            # the first stage has the first two tasks
            counts = {0: S3_STAGE // 2 + S3_STAGE % 2, 1: S3_STAGE // 2}
        else:
            # half of each later stage is the new task
            new = int(round(S3_STAGE * 0.5))
            counts = {p + 1: new}
            base, rem = divmod(S3_STAGE - new, p + 1)
            for j in range(p + 1):
                counts[j] = base + (1 if j < rem else 0)
        stage = [i for i, c in counts.items() for _ in range(c)]
        rng.shuffle(stage)
        idx += stage
    return idx


STREAMS = {
    "balanced": dict(order=balanced, tasks=["banking77", "clinc150", "chemistry", "gsm", "minicheck", "tablebench"]),
    "ehe_gsm": dict(order=abrupt_swap, tasks=["gsm", "tablebench"], stages=["gsm", "tablebench", "gsm"]),
    "heh_gsm": dict(order=abrupt_swap, tasks=["gsm", "tablebench"], stages=["tablebench", "gsm", "tablebench"]),
    "incremental_easy_first": dict(order=incremental, tasks=["banking77", "gsm", "clinc150", "tablebench", "chemistry"]),
    "incremental_hard_first": dict(order=incremental, tasks=["tablebench", "chemistry", "banking77", "gsm", "clinc150"]),
}


def permute(rows, n, seed):
    head = rows[:n]
    random.Random(seed).shuffle(head)
    return head + rows[n:]


def build(name, data, seed):
    cfg = STREAMS[name]
    tasks = [TASKS[t](data) for t in cfg["tasks"]]
    pools = [t.rows for t in tasks]
    idx = cfg["order"](cfg, [len(p) for p in pools], random.Random(seed))
    # seed 0 keeps the file order
    if seed != 0:
        pools = [permute(p, idx.count(i), f"{seed}:{i}") for i, p in enumerate(pools)]
    pos = [0] * len(pools)
    out = []
    for i in idx:
        t, row = tasks[i], pools[i][pos[i]]
        pos[i] += 1
        answer = t.teacher[row["id"]]
        msgs = [{"role": "system", "content": prompts.SYSTEM[t.name]}, {"role": "user", "content": t.user(row)}]
        wrapped = Template(prompts.TEACHER[t.kind]).substitute(orig_content=msgs[1]["content"], output_text=answer)
        out.append({"id": row["id"], "task": t, "row": row, "teacher": answer, "msgs": msgs,
                    "teacher_msgs": [msgs[0], {"role": "user", "content": wrapped}]})
    return out
