import math
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_NEW_TOKENS = 2048
MAX_MODEL_LEN = 8192
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


class Student:
    def __init__(self, path, gpu_mem, seed):
        self.seed = seed
        self.path = path
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype="auto", device_map="cuda:0")
        self.tok = AutoTokenizer.from_pretrained(path)
        cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, target_modules="all-linear", bias="none", task_type="CAUSAL_LM")
        self.model = get_peft_model(self.model, cfg)
        # vllm reseeds random, numpy and torch here, so routers need to be built after this
        if os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0") != "0":
            raise RuntimeError("VLLM_ENABLE_V1_MULTIPROCESSING must be 0")
        from vllm import LLM, SamplingParams
        self.sampling = SamplingParams
        self.llm = LLM(model=path, gpu_memory_utilization=gpu_mem, max_model_len=MAX_MODEL_LEN, enforce_eager=False, seed=seed)
        self.params = SamplingParams(n=1, repetition_penalty=1.0, temperature=0.0, top_p=1.0, top_k=-1, min_p=0.0,
                                     max_tokens=MAX_NEW_TOKENS, seed=seed)
        self.synced = False

    def frozen(self):
        ref = AutoModelForCausalLM.from_pretrained(self.path, dtype=torch.bfloat16, device_map=str(self.model.device))
        ref.eval()
        for p in ref.parameters():
            p.requires_grad = False
        return ref

    def prompt(self, msgs):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def text(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def generate(self, prompts):
        if not self.synced:
            self.sync()
        outs = self.llm.generate(prompts, sampling_params=self.params, use_tqdm=False)
        return [list(o.outputs[0].token_ids) for o in outs]

    def rollout(self, prompts, max_tokens):
        params = self.sampling(temperature=0.0, top_p=1.0, max_tokens=max_tokens, n=1, seed=self.seed)
        outs = self.llm.generate(prompts, sampling_params=params, use_tqdm=False)
        return [self.text(o.outputs[0].token_ids) for o in outs]

    def sync(self):
        # load the merged LoRA weights into vllm
        net = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
        with torch.no_grad():
            self.model.merge_adapter()
            for name, p in self.model.named_parameters():
                if self.model.prefix not in name:
                    net.load_weights([(name.removeprefix("base_model.model.").replace(".base_layer", ""), p.data)])
            self.model.unmerge_adapter()
        self.llm.reset_prefix_cache()
        self.synced = True

    def feature(self, prompt, text):
        x = self.tok([prompt + text], return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            self.model.eval()
            out = self.model(**x, output_hidden_states=True, return_dict=True)
        return out.hidden_states[-1][:, -1, :].squeeze(0).cpu()

    def confidence(self, prompt, ids):
        # includes the eos token
        if not ids:
            return 0.0
        p = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        full = torch.cat([p, torch.tensor([ids], dtype=torch.long)], dim=1).to(self.model.device)
        n = p.shape[1]
        with torch.no_grad():
            self.model.eval()
            logits = self.model(input_ids=full).logits
        logp = torch.log_softmax(logits[0, n - 1:n + len(ids) - 1, :], dim=-1)
        return math.exp(logp.gather(1, full[0, n:].unsqueeze(1)).squeeze(1).mean().item())
