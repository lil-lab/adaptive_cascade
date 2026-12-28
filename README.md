# Trading Off Autonomy and Learning with Adaptive LLM Cascades

This is the official repo for our paper: Trading Off Autonomy and Learning with Adaptive LLM Cascades (link to be added)

Yilun Hua and Yoav Artzi

In our cascade, a small student model (Qwen2.5-3B-Instruct) answers a stream of user queries, and a router decides whether to also call a large teacher model (Gemini). The router is a contextual bandit that is learned online, and the student is distilled from the teacher's responses whenever the teacher is called.

## Prerequisites

This repo requires python>=3.13 and a GPU. Please install the dependencies via `pip install -r requirements.txt`

## Data

Please download the data from [lil-lab/adaptive_cascade_data](https://huggingface.co/datasets/lil-lab/adaptive_cascade_data) and put it under `data/` in this repo. It contains the six tasks we use (Banking77, CLINC150, GSM-Symbolic, MiniCheck, Tablebench and Chemistry) and the teacher responses for every query. We cache the teacher responses so that you can run all experiments without access to the Gemini API.

## Running Experiments

There is one script per stream family in `scripts`:

- `s1_balanced.sh` runs S1, where all six tasks are mixed.
- `s2_abrupt_swap.sh` runs S2. Set `STREAM` to `ehe_gsm` (GSM, then Tablebench, then GSM) or `heh_gsm` (the reverse).
- `s3_incremental.sh` runs S3. Set `STREAM` to `incremental_easy_first` or `incremental_hard_first`.

For example:

```
OUT=runs/balanced bash scripts/s1_balanced.sh
STREAM=heh_gsm TAU=0.5 OUT=runs/heh_gsm bash scripts/s2_abrupt_swap.sh
```

`OUT` is the output folder and is required. `TAU` sets the trade-off between performance and teacher calls, and a lower value makes more teacher calls.

Each run saves `config.json` and `predictions.json` to `OUT`. At the end of a run, the script prints the teacher call rate, the agreement with the teacher, and the accuracy, both for the whole stream and for each task. You can print them again with

```
python score.py <run folder>/predictions.json
```
