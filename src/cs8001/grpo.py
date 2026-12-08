import random
from dataclasses import dataclass
from typing import Literal

import torch
import trl
from transformers import TrainerState, set_seed

from cs8001.evaluate import post_scores


def score_completions(completions: list[list[dict[str, str]]], task_id: list[str], generated_tests: bool = False) -> list[float]:
    results = post_scores([{"task_id": task, "completion": completion[0]["content"], "generated_tests": generated_tests}
                           for task, completion in zip(task_id, completions, strict=True)])
    return [float(result["passed"]) for result in results]


def reward_pass(completions: list[list[dict[str, str]]], task_id: list[str], **kwargs) -> list[float]:
    return score_completions(completions, task_id)


def reward_generated_tests(completions: list[list[dict[str, str]]], task_id: list[str], **kwargs) -> list[float]:
    return score_completions(completions, task_id, generated_tests=True)


def reward_random(completions: list[list[dict[str, str]]], task_id: list[str], trainer_state: TrainerState,
                  **kwargs) -> list[float]:
    rewards = score_completions(completions, task_id)
    starts = [position for position in range(len(task_id)) if position == 0 or task_id[position] != task_id[position - 1]]
    groups = [rewards[start:end] for start, end in zip(starts, [*starts[1:], len(task_id)])]
    if len({len(group) for group in groups}) != 1:
        raise ValueError(f"groups of unequal size {sorted({len(group) for group in groups})}: a group was split")
    for number, group in enumerate(groups):
        random.Random(f"0:{trainer_state.global_step}:{number}").shuffle(group)
    return [reward for group in groups for reward in group]


class GRPOTrainer(trl.GRPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        set_seed(self.args.seed)

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, **kwargs):
        if kwargs.get("compute_aux_loss") or any(value is not None for key, value in kwargs.items()
                                                 if key not in ("batch_size", "compute_entropy", "compute_aux_loss")):
            raise ValueError(f"written for text models without an aux loss: {kwargs}")
        logps, entropies = [], []
        for ids, mask in zip(input_ids, attention_mask):
            kept = mask.nonzero().flatten()
            start, end = kept[0].item(), kept[-1].item() + 1
            right_pad = input_ids.size(1) - end
            if not mask[start:end].all() or right_pad >= logits_to_keep:
                raise ValueError(f"a row is not left padding, prompt, completion, right padding: {mask.tolist()}")
            row_logps, row_entropies, _ = super()._get_per_token_logps_and_entropies(
                model, ids[None, start:end], mask[None, start:end], logits_to_keep - right_pad, **kwargs)
            logps.append(torch.nn.functional.pad(row_logps, (0, right_pad)))
            if row_entropies is not None:
                entropies.append(torch.nn.functional.pad(row_entropies, (0, right_pad)))
        return torch.cat(logps), torch.cat(entropies) if entropies else None, None


class OnlineRFTTrainer(GRPOTrainer):
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        self.rewards_per_func = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        return self.rewards_per_func

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        output["advantages"] = self.rewards_per_func[:, 0].clone()
        return output


METHODS = {
    "grpo": (GRPOTrainer, reward_pass),
    "online_rft": (OnlineRFTTrainer, reward_pass),
    "random_reward": (GRPOTrainer, reward_random),
    "generated_tests": (GRPOTrainer, reward_generated_tests),
}


@dataclass
class MethodArguments:
    method: Literal["grpo", "online_rft", "random_reward", "generated_tests"]


def main() -> None:
    parser = trl.TrlParser((MethodArguments, trl.GRPOConfig, trl.ModelConfig, trl.DatasetMixtureConfig))
    method_args, args, model_args, dataset_args = parser.parse_args_and_config()
    args.model_init_kwargs = {"dtype": model_args.dtype}
    trainer_class, reward = METHODS[method_args.method]
    trainer = trainer_class(model=model_args.model_name_or_path, reward_funcs=reward, args=args,
                            train_dataset=trl.get_dataset(dataset_args)["train"])
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
