import argparse
import json
import os

import transformers

import distill
import score
import stream
import student as student_module
from agent import Agent
from distill import Distiller
from routers import MLP, Conf, LinUCB
from student import Student

ENGINE_SEED = 42
# flag -> where the default lives
SETTINGS = {
    "lr": (distill, "LR"),
    "batch": (distill, "BATCH"),
    "accum": (distill, "ACCUM"),
    "replay": (distill, "REPLAY"),
    "buffer": (distill, "BUFFER"),
    "lora_r": (student_module, "LORA_R"),
    "lora_alpha": (student_module, "LORA_ALPHA"),
    "lora_dropout": (student_module, "LORA_DROPOUT"),
    "s2_stage": (stream, "S2_STAGE"),
    "s3_stage": (stream, "S3_STAGE"),
    "alpha": (LinUCB, "alpha"),
    "reg": (LinUCB, "reg"),
    "mlp_hidden": (MLP, "hidden"),
    "mlp_dropout": (MLP, "dropout"),
    "mlp_lr": (MLP, "lr"),
    "mlp_threshold": (MLP, "threshold"),
    "mlp_decay": (MLP, "decay"),
    "mlp_decay_period": (MLP, "decay_period"),
    "mlp_calibration": (MLP, "calibration"),
    "mlp_warmup": (MLP, "warmup"),
    "delta": (Conf, "delta"),
    "cold_start": (Conf, "cold_start"),
}


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--stream", required=True, choices=sorted(stream.STREAMS))
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--gpu_mem", type=float, default=0.2)
    p.add_argument("--disable_no_tc", action="store_true", help="vanilla LinUCB")
    p.add_argument("--no_train", action="store_true", help="never train the student")
    # tau -> linucb, mu -> mlp, risk -> conf
    method = p.add_mutually_exclusive_group(required=True)
    for k in ("tau", "mu", "risk"):
        method.add_argument(f"--{k}", type=float)
    for k, (obj, attr) in SETTINGS.items():
        v = getattr(obj, attr)
        if isinstance(v, list):
            p.add_argument(f"--{k}", type=int, nargs="+", default=v)
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    args = p.parse_args()
    for k, (obj, attr) in SETTINGS.items():
        setattr(obj, attr, getattr(args, k))

    os.makedirs(args.out)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    transformers.set_seed(args.seed)
    insts = stream.build(args.stream, args.data, args.seed)
    student = Student(args.model, args.gpu_mem, args.seed or ENGINE_SEED)
    dim, device = student.model.config.hidden_size, student.model.device
    if args.tau is not None:
        router = LinUCB(dim, device, args.tau, args.disable_no_tc)
    elif args.mu is not None:
        router = MLP(dim, device, args.seed, args.mu)
    else:
        router = Conf(args.risk)
    agent = Agent(student, router, Distiller(student, not args.no_train), args.out)
    agent.run(insts)
    score.show(agent.rows)


if __name__ == "__main__":
    main()
