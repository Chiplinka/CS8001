"""The reward and the PPO trainer that we add to verl."""

import transfer_queue as tq
from omegaconf import DictConfig
from transfer_queue import KVBatchMeta
from verl.trainer.ppo.v1 import PPOTrainerSync, register_trainer

from cs8001.evaluate import post_scores


def compute_score(data_source: str, solution_str: str, ground_truth: str,
                  extra_info: dict[str, str] | None = None) -> dict[str, float | str]:
    """Reward an output that passes its problem's sample tests."""
    [result] = post_scores([{"task_id": ground_truth, "completion": solution_str}])
    return {"score": float(result["passed"]), "verdict": result["verdict"]}


@register_trainer("decoupled_gae")
class DecoupledGAETrainer(PPOTrainerSync):
    """PPO that uses one lambda for the advantages and lambda = 1 for the critic's targets."""

    def __init__(self, config: DictConfig) -> None:
        # The config names this class here, but verl's own code expects "sync"
        config.trainer.v1.trainer_mode = "sync"
        super().__init__(config)

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Run verl's GAE twice: with lambda = 1 for the returns, then with the config's lambda for the advantages."""
        lam = self.config.algorithm.lam
        self.config.algorithm.lam = 1.0
        super()._compute_advantage(batch, metrics)
        returns = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["returns"])
        self.config.algorithm.lam = lam
        super()._compute_advantage(batch, metrics)
        # The second call also wrote returns, so put back those of the first
        return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=returns)
