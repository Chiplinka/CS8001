"""GRPO and online RFT in TRL, with a reward from the tests."""

import random
from dataclasses import dataclass
from typing import Any, Literal

import torch
import trl
from transformers import TrainerState, set_seed

from cs8001.evaluate import post_scores


def score_completions(completions: list[list[dict[str, str]]], task_id: list[str], generated_tests: bool = False) -> list[float]:
    """Run the tests on each output: 1 if it passes all of them, otherwise 0."""
    results = post_scores([{"task_id": task, "completion": completion[0]["content"], "generated_tests": generated_tests}
                           for task, completion in zip(task_id, completions, strict=True)])
    return [float(result["passed"]) for result in results]


def reward_pass(completions: list[list[dict[str, str]]], task_id: list[str], **kwargs: Any) -> list[float]:
    """Reward an output that passes its problem's sample tests."""
    return score_completions(completions, task_id)


def reward_generated_tests(completions: list[list[dict[str, str]]], task_id: list[str], **kwargs: Any) -> list[float]:
    """Reward an output that passes the sample tests and the generated tests."""
    return score_completions(completions, task_id, generated_tests=True)


def reward_random(completions: list[list[dict[str, str]]], task_id: list[str], trainer_state: TrainerState,
                  **kwargs: Any) -> list[float]:
    """Shuffle the rewards among the outputs of each prompt, so that they say nothing about the output."""
    rewards = score_completions(completions, task_id)
    # TRL puts the outputs of a prompt next to each other
    starts = [position for position in range(len(task_id)) if position == 0 or task_id[position] != task_id[position - 1]]
    groups = [rewards[start:end] for start, end in zip(starts, [*starts[1:], len(task_id)])]
    if len({len(group) for group in groups}) != 1:
        raise ValueError(f"groups of unequal size {sorted({len(group) for group in groups})}: a group was split")
    for number, group in enumerate(groups):
        random.Random(f"0:{trainer_state.global_step}:{number}").shuffle(group)
    return [reward for group in groups for reward in group]


class GRPOTrainer(trl.GRPOTrainer):
    """TRL's GRPO trainer, with our seed and less padding. The GRPO loss and advantages are TRL's."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # vLLM samples with the global random state and resets it when it starts
        set_seed(self.args.seed)

    def _get_per_token_logps_and_entropies(self, model: torch.nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                                           logits_to_keep: int, **kwargs: Any
                                           ) -> tuple[torch.Tensor, torch.Tensor | None, None]:
        """Compute the log-probabilities one row at a time without its padding: the same values from fewer tokens."""
        if kwargs.get("compute_aux_loss") or any(value is not None for key, value in kwargs.items()
                                                 if key not in ("batch_size", "compute_entropy", "compute_aux_loss")):
            raise ValueError(f"written for text models without an aux loss: {kwargs}")
        logps, entropies = [], []
        for ids, mask in zip(input_ids, attention_mask):
            # A row is left padding, prompt, output, right padding. Keep what is between the paddings
            kept = mask.nonzero().flatten()
            start, end = kept[0].item(), kept[-1].item() + 1
            right_pad = input_ids.size(1) - end
            if not mask[start:end].all() or right_pad >= logits_to_keep:
                raise ValueError(f"a row is not left padding, prompt, completion, right padding: {mask.tolist()}")
            row_logps, row_entropies, _ = super()._get_per_token_logps_and_entropies(
                model, ids[None, start:end], mask[None, start:end], logits_to_keep - right_pad, **kwargs)
            # Put the right padding back, because TRL expects rows of equal length
            logps.append(torch.nn.functional.pad(row_logps, (0, right_pad)))
            if row_entropies is not None:
                entropies.append(torch.nn.functional.pad(row_entropies, (0, right_pad)))
        return torch.cat(logps), torch.cat(entropies) if entropies else None, None


class OnlineRFTTrainer(GRPOTrainer):
    """Online RFT: train only on the outputs that pass, with equal weight."""

    def _calculate_rewards(self, inputs: list[dict[str, Any]], prompts: list, completions: list,
                           completion_ids_list: list[list[int]]) -> torch.Tensor:
        """Keep the rewards, to use them as advantages."""
        self.rewards_per_func = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        return self.rewards_per_func

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        """Replace GRPO's advantages with the rewards."""
        output = super()._generate_and_score_completions(inputs)
        # With advantage 1 for a pass and 0 for a failure, failed outputs add nothing to the loss
        output["advantages"] = self.rewards_per_func[:, 0].clone()
        return output


@dataclass
class MethodArguments:
    """The `method` line of a config file."""

    method: Literal["grpo", "online_rft", "random_reward", "generated_tests"]


def main() -> None:
    """Train from a config file. This is a shortened version of `trl/scripts/grpo.py` in TRL 1.16.0."""
    parser = trl.TrlParser((MethodArguments, trl.GRPOConfig, trl.ModelConfig, trl.DatasetMixtureConfig))
    method_args, args, model_args, dataset_args = parser.parse_args_and_config()
    args.model_init_kwargs = {"dtype": model_args.dtype}
    match method_args.method:
        case "grpo":
            trainer_class, reward = GRPOTrainer, reward_pass
        case "online_rft":
            trainer_class, reward = OnlineRFTTrainer, reward_pass
        case "random_reward":
            trainer_class, reward = GRPOTrainer, reward_random
        case "generated_tests":
            trainer_class, reward = GRPOTrainer, reward_generated_tests
    trainer = trainer_class(model=model_args.model_name_or_path, reward_funcs=reward, args=args,
                            train_dataset=trl.get_dataset(dataset_args)["train"])
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
