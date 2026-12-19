"""Temporary correction for Ray #69038. See LEARNER_PLAN.md section 5 before removal."""

from typing import cast

import torch
from ray.rllib.algorithms.impala.torch.impala_torch_learner import IMPALATorchLearner
from ray.rllib.algorithms.impala.torch.vtrace_torch_v2 import make_time_major, vtrace_torch
from ray.rllib.connectors.learner import AddNextObservationsFromEpisodesToTrainBatch
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner import ENTROPY_KEY

from .models import RasterContextModule, UnitScorerModule


def next_observations(observation_space, action_space):
    """Keep the successor of each choice when Ray slices the episodes."""
    return AddNextObservationsFromEpisodesToTrainBatch()


class SuccessorIMPALALearner(IMPALATorchLearner):
    """Bootstrap ordered, feedforward traces from the next planning state."""

    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        module = cast(RasterContextModule | UnitScorerModule, self.module[module_id].unwrapped())
        policy = module.get_train_action_dist_cls().from_logits(fwd_out[Columns.ACTION_DIST_INPUTS])
        length = config.get_rollout_fragment_length()

        def time_major(column) -> torch.Tensor:
            return cast(torch.Tensor, make_time_major(column, trajectory_len=length))

        logp = time_major(policy.logp(batch[Columns.ACTIONS]))
        values = time_major(module.compute_values(batch, embeddings=fwd_out.get(Columns.EMBEDDINGS)))
        mask = time_major(batch[Columns.LOSS_MASK].float())
        discounts = cast(float, config.gamma) * (1 - time_major(batch[Columns.TERMINATEDS].float())) * mask

        with torch.no_grad():
            # Only the last trace can end at a choice whose successor is outside the minibatch.
            if discounts[-1, -1] > 0:
                successor = {name: tensor[-1:] for name, tensor in batch[Columns.NEXT_OBS].items()}
                final = module.compute_values({Columns.OBS: successor})
            else:
                final = values.new_zeros(1)
            targets, advantages = vtrace_torch(
                target_action_log_probs=logp,
                behaviour_action_log_probs=time_major(batch[Columns.ACTION_LOGP]),
                discounts=discounts,
                rewards=time_major(batch[Columns.REWARDS]),
                values=values,
                bootstrap_values=torch.cat((values[0, 1:], final)),
                clip_rho_threshold=config.vtrace_clip_rho_threshold,
                clip_pg_rho_threshold=config.vtrace_clip_pg_rho_threshold,
            )

        count = mask.sum()
        pi_loss = -(logp * advantages * mask).sum()
        vf_loss = 0.5 * ((values - targets).square() * mask).sum()
        entropy = (time_major(policy.entropy()) * mask).sum() / count
        mean_pi_loss = pi_loss / count
        mean_vf_loss = vf_loss / count
        self.metrics.log_dict(
            {
                "pi_loss": pi_loss,
                "mean_pi_loss": mean_pi_loss,
                "vf_loss": vf_loss,
                "mean_vf_loss": mean_vf_loss,
                ENTROPY_KEY: entropy,
            },
            key=module_id,
            window=1,
        )
        coefficient = cast(torch.Tensor, self.entropy_coeff_schedulers_per_module[module_id].get_current_value())
        return mean_pi_loss + config.vf_loss_coeff * mean_vf_loss - coefficient * entropy
