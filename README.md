# GRPO for x86-to-ARMv8 assembly translation

## 1. Mac: create the VM

Install [Tart](https://tart.run/quick-start/). The image takes about 65 GB of disk. The second command gives the VM 10
CPU cores and 12 GB of memory, as ours had.

```bash
tart clone ghcr.io/cirruslabs/macos-ventura-xcode:14.3.1 gg-ventura
tart set gg-ventura --cpu 10 --memory 12288
tart run --no-graphics gg-ventura
```

Leave it running. In another terminal, log in (user and password `admin`), check for Apple clang 14.0.3, and install
Python 3.12:

```bash
ssh admin@$(tart ip gg-ventura)
clang --version
curl -O https://www.python.org/ftp/python/3.12.10/python-3.12.10-macos11.pkg
sudo installer -pkg python-3.12.10-macos11.pkg -target /
```

## 2. VM: install and build the data

```bash
git clone --recursive https://github.com/eshiraishi/CS8001
cd CS8001
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[data,reward]"
cs8001-build-data
```

For the report, the steps that do not compile code ran on the Mac itself.

## 3. VM: start the scoring server

Keep both commands running, each in its own terminal, until step 7 is done. The second one lets the GPU host reach the server.

```bash
uvicorn cs8001.server:app --port 8765 --no-access-log
ssh -N -R 8765:localhost:8765 <gpu-host>
```

## 4. GPU host: install

```bash
git clone --recursive https://github.com/eshiraishi/CS8001
cd CS8001
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[train]"
```

verl needs an environment of its own. The last command builds `flash-attn` from source against the installed torch. It takes
about 25 minutes and needs `CUDA_HOME` set.

```bash
python3.12 -m venv .venv-verl
source .venv-verl/bin/activate
pip install -e ".[verl]"
pip install --no-build-isolation -e ".[flash-attn]"
```

Then copy the data over, **from the VM**:

```bash
rsync -a data <gpu-host>:CS8001/
```

## 5. GPU host: SFT and the RL training set

```bash
cs8001-train configs/sft_seed0.yaml
cs8001-build-training-set
```

Then add the generated tests **in the VM**, and restart the scoring server:

```bash
rsync -a <gpu-host>:CS8001/data/rl/ data/rl/
cs8001-build-data
```

## 6. GPU host: train the other methods

`cs8001-train` trains the runs one after another, and skips the SFT model of step 5. In `.venv`:

```bash
cs8001-train configs/*.yaml
```

In `.venv-verl`, for PPO, GRPO and DAPO in verl:

```bash
cs8001-train configs/verl/*.yaml
```

## 7. GPU host: evaluate

In `.venv`. Each command takes a benchmark and one or more models, and writes to `results/`.

16 samples per validation problem, for the final models and the other learning rates:

```bash
cs8001-evaluate sampling codenet_val runs/{sft,sft_on_rl_tasks}_seed*
cs8001-evaluate sampling codenet_val runs/*/checkpoint-368
cs8001-evaluate sampling codenet_val runs/half_training_set_seed*/checkpoint-184
cs8001-evaluate sampling codenet_val runs/verl_ppo_seed0/global_step_460/actor/huggingface
cs8001-evaluate sampling codenet_val runs/verl_{grpo,dapo}_seed*/global_step_368/actor/huggingface
```

The same for the earlier checkpoints of the learning curves:

```bash
cs8001-evaluate sampling codenet_val runs/grpo_seed*/checkpoint-{92,184,276}
cs8001-evaluate sampling codenet_val runs/online_rft_seed*/checkpoint-184
cs8001-evaluate sampling codenet_val runs/half_training_set_seed*/checkpoint-92
cs8001-evaluate sampling codenet_val runs/random_reward_seed*/checkpoint-{184,276}
```

Other sampling temperatures on validation:

```bash
cs8001-evaluate sampling --temperature 0 --samples 1 codenet_val runs/sft_seed0 \
  runs/{grpo,online_rft}_seed*/checkpoint-368
for temperature in 0.2 0.4 0.6 0.8; do
  cs8001-evaluate sampling --temperature $temperature codenet_val runs/sft_seed0 \
    runs/{grpo,online_rft}_seed*/checkpoint-368
done
```

Beam search on validation (CodeNet and Codeforces):

```bash
for benchmark in codenet_val codeforces_val; do
  cs8001-evaluate beam-search $benchmark ahmedheakl/gg-armv8-O2 runs/sft_seed0 \
    runs/{grpo,online_rft}_seed*/checkpoint-368 \
    runs/verl_dapo_seed0/global_step_368/actor/huggingface
done
```

The test split, HumanEval-C and BringUp:

```bash
cs8001-evaluate sampling codenet_test ahmedheakl/gg-armv8-O2 runs/sft_seed0 \
  runs/verl_dapo_seed*/global_step_368/actor/huggingface
for benchmark in codenet_test humaneval bringup; do
  cs8001-evaluate beam-search $benchmark ahmedheakl/gg-armv8-O2 runs/sft_seed0 \
    runs/verl_dapo_seed*/global_step_368/actor/huggingface
done
```

## 8. VM: run the full tests

The scoring server ran only each problem's sample tests. This step runs the online judges' full tests on the outputs that
passed those, and BringUp's own tests. They have time limits, so stop the server and run nothing else on the Mac.

```bash
rsync -a <gpu-host>:CS8001/results .
cs8001-run-tests
```

## 9. VM: numbers and charts

Each script prints its numbers, and all but `text_numbers.py` write a chart to `analysis/<name>.pdf`.

```bash
pip install -e ".[analysis]"
python analysis/results.py        # Figure 3 and Table 1
python analysis/parameters.py     # learning curves, learning rate and temperature
python analysis/gap.py            # GRPO against online RFT, by decoding
python analysis/text_numbers.py   # numbers quoted in the text
python analysis/test_split.py     # test split: DAPO against SFT and GG
```

## Data and models

There is nothing to download by hand: `cs8001-build-data` downloads the data, and training and evaluation download the models.
Every dataset is pinned to one version in the code, except the AOJ tests, which have no versions.

Training and evaluation data:

- **CodeNet:** programs from [iNeil77/CodeNet](https://huggingface.co/datasets/iNeil77/CodeNet), problems and sample tests from
  [Elfsong/codenet_metadata](https://huggingface.co/datasets/Elfsong/codenet_metadata), and full tests from
  [Aizu Online Judge (AOJ)](https://onlinejudge.u-aizu.ac.jp/).
- **Codeforces:** problems and tests from [open-r1/codeforces](https://huggingface.co/datasets/open-r1/codeforces), and programs
  from [open-r1/codeforces-submissions](https://huggingface.co/datasets/open-r1/codeforces-submissions).
- **MBPP in C:** [LLM4Binary/decompile-eval](https://huggingface.co/datasets/LLM4Binary/decompile-eval).
- **GG's training pairs:** [ahmedheakl/gg-armv8-O2-instruct](https://huggingface.co/datasets/ahmedheakl/gg-armv8-O2-instruct).
- **Generated tests for the reward:**
  [ByteDance-Seed/Code-Contests-Plus](https://huggingface.co/datasets/ByteDance-Seed/Code-Contests-Plus).
- **HumanEval-C:** [ahmedheakl/gg-bench-armv8-O2](https://huggingface.co/datasets/ahmedheakl/gg-bench-armv8-O2), with C code and
  tests from [ahmedheakl/asmbench_source](https://huggingface.co/datasets/ahmedheakl/asmbench_source).
- **BringUp:** [ahmedheakl/gg-bench-bringup-O2](https://huggingface.co/datasets/ahmedheakl/gg-bench-bringup-O2).

To remove copies of the evaluation programs from GG's training pairs, we also use the C code of those pairs. It comes from
[AnghaBench](https://github.com/brenocfg/AnghaBench) and from GG's copy of The Stack, in three parts:
[the_stack_data_c_0](https://huggingface.co/datasets/ahmedheakl/the_stack_data_c_0),
[the_stack_data_c_1](https://huggingface.co/datasets/ahmedheakl/the_stack_data_c_1) and
[the_stack_data_c_2](https://huggingface.co/datasets/ahmedheakl/the_stack_data_c_2).

SFT starts from [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct). We compare with
GG's model, [ahmedheakl/gg-armv8-O2](https://huggingface.co/ahmedheakl/gg-armv8-O2).

## Code from others

`gg/` is the [Guaranteed Guess](https://github.com/ahmedheakl/Guaranteed-Guess) (GG) repository of Heakl et al., included as a
Git submodule. We did not change it. From it we use:

- **BringUp:** the programs, tests and Makefile in `gg/eval/bringup-bench`, which GG took from
  [Bringup-Bench](https://github.com/toddmaustin/bringup-bench). `cs8001-run-tests` runs them, and the data step uses the
  programs to remove copies from the training data.
- **Prompt and beam search:** our code uses GG's prompt text and its beam size of 8.
- **SFT settings:** `configs/sft_seed0.yaml` follows GG's training settings, and its comments mark what differs.

We wrote the code in `src/` and `analysis/`. It uses the libraries listed in `pyproject.toml`.

## License

Copyright 2026 Enzo Shiraishi Nunes da Silva, Sergei Pasynkov and Zayed Khaled Mohammed Al-Tamimi.

This project is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).

It uses [Guaranteed Guess](https://github.com/ahmedheakl/Guaranteed-Guess), Copyright (c) 2025 Ahmed Heakl, licensed under the
MIT License and included unmodified as the Git submodule `gg/`. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). The datasets
and models that the code downloads are subject to their own licenses.
