# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import re
import time
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pprint import pprint
from string import Template
from typing import Any, Optional

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.model import compute_position_id_with_mask
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.torch_functional import postprocess_data
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.config import FSDPEngineConfig
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        """Create Ray resource pools for distributed training.

        Initializes resource pools based on the resource pool specification,
        with each pool managing GPU resources across multiple nodes.
        For FSDP backend, uses max_colocate_count=1 to merge WorkerGroups.
        For Megatron backend, uses max_colocate_count>1 for different models.
        """
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, using max_colocate_count=3: actor_critic_ref, rollout, reward model (optional)
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=3, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray._private.state.available_resources_per_node()
        node_available_gpus = {
            node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0)
            for node, node_info in node_available_resources.items()
        }

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum(
            [n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes]
        )
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]

        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]
        # Add sum_pi_squared for Optimal Token Baseline
        if adv_estimator in (AdvantageEstimator.OPTIMAL_TOKEN_BASELINE, AdvantageEstimator.TIR_OPTIMAL_TOKEN_BASELINE):
            # Check if sum_pi_squared is available
            assert "sum_pi_squared" in data.batch, (
                "Step-dependent optimal baseline requires sum_pi_squared from actor. "
                "Please set actor.calculate_sum_pi_squared=True in config."
            )
            adv_kwargs["sum_pi_squared"] = data.batch["sum_pi_squared"]
            # Get pre-computed rollout IS weights if available
            rollout_is_weights = data.batch.get("rollout_is_weights", None)
            adv_kwargs["rollout_is_weights"] = rollout_is_weights

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, vLLM, and SGLang integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            reward_fn: Function for computing rewards during training.
            val_reward_fn: Function for computing rewards during validation.
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = config.actor_rollout_ref.actor.get("self_distillation", {}).get("reprompt_truncation", "error")
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping or Role.ActorRolloutRef in role_worker_mapping, (
                f"{role_worker_mapping.keys()=}"
            )

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.config)
        # legacy reward model implementation
        self.use_rm = need_reward_model(self.role_worker_mapping)
        self.use_reward_loop = self.config.reward_model.use_reward_loop

        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)
        self.use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")

        # SDPO-CoT teacher state
        self.teacher_wg = None
        self.teacher_async_rollout_manager = None  # AgentLoopManager for teacher generation
        self.inner_loop_step_counter: int = 0
        self.prev_batch_avg_reward: Optional[float] = None
        self._outer_loop_count: int = 0

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("train_max_samples", -1),
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("val_max_samples", -1),
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        num_workers = self.config.data["dataloader_num_workers"]

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        lines = []
        for i in range(n):
            entry = {k: v[i] for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk.
        Args:
            batch (DataProto): The batch containing rollout data
            reward_extra_infos_dict (dict): Additional reward information to log
            timing_raw (dict): Timing information for profiling
            rollout_data_dir (str): Directory path to save the rollout data
        """
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = reward_extra_infos_dict.copy()
            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_dict.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _compute_or_extract_reward(
        self,
        batch: DataProto,
        reward_fn=None,
        return_dict: bool = False,
        sum_reward: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]] | torch.Tensor | dict[str, Any]:
        """
        Compute or extract reward from batch.

        When use_reward_loop=True, rewards are already computed during generate_sequences
        and stored in rm_scores. This method directly extracts them instead of calling
        reward functions which would only perform format conversion.

        Args:
            batch: DataProto containing the batch data
            reward_fn: Reward function to use if rm_scores doesn't exist (for training/validation)
            return_dict: Whether to return dict format with reward_extra_info (for validation)
            sum_reward: Whether to sum reward tensor along last dimension (for REMAX baseline)

        Returns:
            If return_dict=True: dict with "reward_tensor" and "reward_extra_info"
            If return_dict=False and sum_reward=True: summed reward_tensor (1D tensor)
            If return_dict=False and sum_reward=False: reward_tensor (2D tensor)
        """
        # When rm_scores already exists, extract it directly (format conversion only)
        if "rm_scores" in batch.batch.keys():
            reward_tensor = batch.batch["rm_scores"]
            if sum_reward:
                reward_tensor = reward_tensor.sum(dim=-1)

            if return_dict:
                # Extract reward_extra_info if available
                reward_extra_keys = batch.meta_info.get("reward_extra_keys", [])
                reward_extra_info = (
                    {key: batch.non_tensor_batch[key] for key in reward_extra_keys} if reward_extra_keys else {}
                )
                return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
            else:
                # If sum_reward=True, only return tensor (for REMAX baseline)
                if sum_reward:
                    return reward_tensor
                # Otherwise, return tuple with reward_extra_info (for training loop)
                reward_extra_keys = batch.meta_info.get("reward_extra_keys", [])
                reward_extra_infos_dict = (
                    {key: batch.non_tensor_batch[key] for key in reward_extra_keys} if reward_extra_keys else {}
                )
                return reward_tensor, reward_extra_infos_dict

        # Otherwise, compute reward using reward_fn
        if reward_fn is None:
            raise ValueError("reward_fn must be provided when rm_scores is not available.")

        if return_dict:
            result = reward_fn(batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            if sum_reward:
                reward_tensor = reward_tensor.sum(dim=-1)
            reward_extra_info = result.get("reward_extra_info", {})
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            reward_tensor, reward_extra_infos_dict = compute_reward(batch, reward_fn)
            if sum_reward:
                reward_tensor = reward_tensor.sum(dim=-1)
            return reward_tensor, reward_extra_infos_dict

    @staticmethod
    def _collect_feedback(
        include_environment_feedback: bool,
        reward_extra_infos_dict: Optional[dict[str, Any]],
        batch_size: int
    ) -> list[Any]:
        """
        Collect environment feedback from reward_extra_infos_dict.

        Args:
            include_environment_feedback: Whether to include environment feedback
            reward_extra_infos_dict: Dictionary containing reward extra information
            batch_size: Size of the batch

        Returns:
            List of feedback strings (or None for entries without feedback)
        """
        feedback_list: list[Any] = [None] * batch_size
        if include_environment_feedback and reward_extra_infos_dict is not None:
            raw_feedback = reward_extra_infos_dict.get("feedback", [])
            for i in range(min(len(raw_feedback), batch_size)):
                # Only include non-empty feedback strings
                if raw_feedback[i] and isinstance(raw_feedback[i], str) and raw_feedback[i].strip():
                    feedback_list[i] = raw_feedback[i]
        return feedback_list

    def _collect_solutions_by_uid(self, batch: DataProto, reward_tensor: torch.Tensor, success_reward_threshold: float) -> dict[Any, list[int]]:
        seq_scores = reward_tensor.sum(dim=-1).detach().cpu().numpy()
        uids = batch.non_tensor_batch["uid"]
        success_by_uid: dict[Any, list[int]] = defaultdict(list)
        for idx, uid in enumerate(uids):
            if seq_scores[idx] >= success_reward_threshold:
                success_by_uid[uid].append(idx)
        return success_by_uid

    @staticmethod
    def _remove_thinking_trace(text: str) -> str:
        """Remove <think>...</think> tags and their content from text."""
        return re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL)

    @staticmethod
    def _extract_python_code_block(text: str) -> str | None:
        """Extract the first ```python...``` code block from text. Returns None if not found."""
        import re
        m = re.search(r'```python\s*\n(.*?)```', text, re.DOTALL)
        if m:
            return m.group(1).strip()
        # Also try without language specifier
        m = re.search(r'```\s*\n(.*?)```', text, re.DOTALL)
        if m:
            return m.group(1).strip()
        return None

    def _get_solution(
        self,
        idx: int,
        success_by_uid: dict[Any, list[int]],
        uids: list[Any],
        response_texts: list[str],
        dont_reprompt_on_self_success: bool = False,
        remove_thinking_from_demonstration: bool = False,
    ) -> Optional[str]:
        uid = uids[idx]
        solution_idxs = success_by_uid[uid]
        if dont_reprompt_on_self_success:
            solution_idxs = [j for j in solution_idxs if j != idx]
        if len(solution_idxs) == 0:
            return None
        solution_idx = solution_idxs[0]  # taking the first successful demonstration effectively selects a random one
        solution_str = response_texts[solution_idx]
        if remove_thinking_from_demonstration:
            solution_str = self._remove_thinking_trace(solution_str)
        return solution_str


    def _maybe_build_self_distillation_batch(
        self,
        batch: DataProto,
        reward_tensor: torch.Tensor,
        reward_extra_infos_dict: Optional[dict[str, list]] = None,
    ) -> Optional[tuple[DataProto, dict[str, float]]]:
        self_distillation_cfg = self.config.actor_rollout_ref.actor.get("self_distillation", None)
        loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
        if self_distillation_cfg is None or loss_mode not in ("sdpo", "sdpo_grpo_mix"):
            return None

        device = batch.batch["input_ids"].device
        response_mask = batch.batch["response_mask"]
        responses = batch.batch["responses"]
        response_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in responses]
        prompt_texts = [msgs[-1]["content"] for msgs in batch.non_tensor_batch["raw_prompt"]]
        batch_size = batch.batch.batch_size[0]

        # Extract feedback if available and include_environment_feedback is enabled
        feedback_list = self._collect_feedback(
            include_environment_feedback=self_distillation_cfg.include_environment_feedback,
            reward_extra_infos_dict=reward_extra_infos_dict,
            batch_size=batch_size,
        )

        success_by_uid = self._collect_solutions_by_uid(batch, reward_tensor, success_reward_threshold=self_distillation_cfg.success_reward_threshold)
        solution_strs = [
            self._get_solution(
                i,
                success_by_uid,
                batch.non_tensor_batch["uid"],
                response_texts,
                self_distillation_cfg.dont_reprompt_on_self_success,
                self_distillation_cfg.get("remove_thinking_from_demonstration", False),
            )
            for i in range(batch_size)
        ]

        def _build_teacher_message(i: int) -> list[dict]:
            system_messages = batch.non_tensor_batch["raw_prompt"][i][:-1]
            has_solution = solution_strs[i] is not None
            has_feedback = feedback_list[i] is not None
            feedback_only_without_solution = self_distillation_cfg.get("environment_feedback_only_without_solution", False)

            # If feedback_only_without_solution is True, only use feedback when no solution exists
            use_feedback = has_feedback and (not feedback_only_without_solution or not has_solution)

            # build solution section
            solution_section = ""
            if has_solution:
                solution_section = self_distillation_cfg.solution_template.format(
                    successful_previous_attempt=solution_strs[i]
                )

            # build feedback section
            feedback_section = ""
            if use_feedback:
                feedback_section = self_distillation_cfg.feedback_template.format(
                    feedback_raw=feedback_list[i]
                )

            # combine solution and feedback sections
            if use_feedback or has_solution:
                reprompt_text = self_distillation_cfg.reprompt_template.format(
                    prompt=prompt_texts[i],
                    solution=solution_section,
                    feedback=feedback_section,
                )
            else:
                reprompt_text = prompt_texts[i]

            return system_messages + [
                {"role": "user", "content": reprompt_text},
            ]


        messages = [_build_teacher_message(i) for i in range(batch_size)]
        enable_thinking = self.config.data.apply_chat_template_kwargs.get("enable_thinking", True) if self.config.data.apply_chat_template_kwargs else True
        teacher_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            continue_final_message=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            max_length=self_distillation_cfg.max_reprompt_len,
            padding=True,
            truncation=True,
        )
        teacher_input_ids = torch.cat([teacher_prompt["input_ids"].to(device), responses], dim=1)
        teacher_attention_mask = torch.cat([teacher_prompt["attention_mask"].to(device), response_mask], dim=1)
        teacher_position_ids = compute_position_id_with_mask(teacher_attention_mask)

        # Compute which samples actually use feedback (accounting for environment_feedback_only_without_solution)
        feedback_only_without_solution = self_distillation_cfg.get("environment_feedback_only_without_solution", False)
        feedback_used = [
            feedback_list[i] is not None and (not feedback_only_without_solution or solution_strs[i] is None)
            for i in range(batch_size)
        ]

        # self_distillation_mask is True if sample has a solution OR feedback is used (i.e., will get a reprompted message)
        self_distillation_mask = torch.tensor(
            [solution_strs[i] is not None or feedback_used[i] for i in range(batch_size)],
            dtype=torch.float32,
            device=device
        )

        uids = set(batch.non_tensor_batch["uid"])
        num_with_feedback_available = sum(1 for f in feedback_list if f is not None)
        num_with_feedback_used = sum(1 for f in feedback_used if f)
        num_with_solution = sum(1 for s in solution_strs if s is not None)
        metrics = {
            "self_distillation/success_group_fraction": len([uid for uid in uids if len(success_by_uid[uid]) > 0]) / len(uids),
            "self_distillation/success_sample_fraction": num_with_solution / batch_size,
            "self_distillation/feedback_available_fraction": num_with_feedback_available / batch_size,
            "self_distillation/feedback_used_fraction": num_with_feedback_used / batch_size,
            "self_distillation/reprompt_sample_fraction": self_distillation_mask.float().mean().item(),
        }
        return DataProto.from_dict(tensors={
            "teacher_input_ids": teacher_input_ids,
            "teacher_attention_mask": teacher_attention_mask,
            "teacher_position_ids": teacher_position_ids,
            "self_distillation_mask": self_distillation_mask,
        }), metrics

    def _generate_teacher_cot(
        self,
        batch: DataProto,
        reward_tensor: torch.Tensor,
        reward_extra_infos_dict: Optional[dict] = None,
    ) -> tuple[DataProto, dict]:
        """Generate k CoT revision suggestions per student response from the teacher model.

        Steps:
        1. Build teacher generation prompts (bs prompts total).
        2. Generate k CoTs per prompt via teacher vLLM → bs*k CoT responses.
        3. Build bs*k reprompt messages: [prompt + CoT_j + student_response].
        4. Compute bs*k teacher log probs on student response tokens via teacher_wg.compute_log_prob().
        5. Average over k → (bs, resp_len) for inner loop distillation.

        Returns:
            cot_data: DataProto with batch tensors of shape (bs*k, ...):
                - cot_responses: CoT token IDs (bs*k, cot_len)
                - cot_response_mask: CoT token mask (bs*k, cot_len)
                - cot_input_ids: [cot_prompt + CoT] token IDs (bs*k, full_len) [for outer loop]
                - cot_attention_mask: full attention mask (bs*k, full_len) [for outer loop]
              meta_info entries (not in batch to avoid size mismatch):
                - teacher_log_probs_avg: (bs, resp_len) — avg over k, for inner loop
                - teacher_log_probs_per_cot: (bs*k, resp_len) — per-CoT, for outer loop
                - student_resp_mask: (bs, resp_len)
                - teacher_rollout_k: int k
                - original_batch_size: int bs
            metrics: dict of CoT-related metrics
        """
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.config.actor import CoTTeacherConfig
        _cot_raw = OmegaConf.to_container(self.config.actor_rollout_ref.actor, resolve=True, throw_on_missing=False)
        cfg = omega_conf_to_dataclass(_cot_raw.get("cot_teacher", {}), CoTTeacherConfig)
        bs = batch.batch.batch_size[0]
        k = cfg.teacher_rollout_k

        # Decode student responses and extract prompts
        responses = batch.batch["responses"]
        response_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in responses]
        prompt_texts = [msgs[-1]["content"] for msgs in batch.non_tensor_batch["raw_prompt"]]
        rewards_list = reward_tensor.sum(-1).tolist()
        ground_truths = [batch.non_tensor_batch["reward_model"][i]["ground_truth"] for i in range(bs)]

        # Collect environment feedback (test output / error messages) if available.
        # The template can use {env_feedback}; if not available, a fallback string is used.
        raw_env_feedback = []
        if reward_extra_infos_dict is not None:
            raw_env_feedback = reward_extra_infos_dict.get("feedback", []) or []
        env_feedbacks = []
        for i in range(bs):
            fb = raw_env_feedback[i] if i < len(raw_env_feedback) else None
            if fb and isinstance(fb, str) and fb.strip():
                env_feedbacks.append(fb.strip())
            else:
                env_feedbacks.append("(No test feedback available)")

        # Collect one successful sample per uid for injection into teacher prompt.
        # Mimics original SDPO: if the group has a correct rollout, show it to the teacher.
        success_threshold_for_cot = 0.5
        success_by_uid_cot = self._collect_solutions_by_uid(batch, reward_tensor, success_threshold_for_cot)
        success_example_texts = [
            self._get_solution(
                i,
                success_by_uid_cot,
                batch.non_tensor_batch["uid"],
                response_texts,
                dont_reprompt_on_self_success=True,   # don't show the student its own correct answer
                remove_thinking_from_demonstration=True,
            )
            for i in range(bs)
        ]

        if cfg.use_repair_teacher:
            # === REPAIR-TEACHER MODE ===
            # Build 3-part teacher prompts
            messages = []
            for i in range(bs):
                parts = []

                # Part 1: Success solution (optional, from same group)
                success_ex = success_example_texts[i]
                if success_ex:
                    if cfg.success_solution_mode == "code_only":
                        code_blk = self._extract_python_code_block(success_ex)
                        sol_text = f"```python\n{code_blk}\n```" if code_blk else success_ex
                    else:
                        sol_text = success_ex
                    parts.append(f"A correct solution for reference:\n{sol_text}")

                # Part 2: Student attempt
                if cfg.student_attempt_mode == "code_only":
                    code_blk = self._extract_python_code_block(response_texts[i])
                    attempt_text = f"```python\n{code_blk}\n```" if code_blk else response_texts[i]
                else:
                    attempt_text = response_texts[i]
                parts.append(f"Student's previous attempt (score={rewards_list[i]:.2f}):\n{attempt_text}")

                # Part 3: Env feedback (optional)
                fb = env_feedbacks[i]
                if fb and fb != "(No test feedback available)":
                    parts.append(f"Test execution result:\n{fb}")

                context = "\n\n".join(parts)
                teacher_content = (
                    f"Below is a competitive programming problem.\n\n"
                    f"{context}\n\n"
                    f"Problem:\n{prompt_texts[i]}\n\n"
                    f"Based on the above, provide a correct and complete Python solution, "
                    f"and briefly summarize the key insight(s) needed to solve this problem."
                )
                sys_msgs = batch.non_tensor_batch["raw_prompt"][i][:-1]
                messages.append(sys_msgs + [{"role": "user", "content": teacher_content}])

            # Teacher CoT generation: always disable thinking
            teacher_gen_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
                continue_final_message=False,
                add_generation_prompt=True,
                enable_thinking=False,
                max_length=cfg.max_cot_len,
                padding=True,
                truncation=True,
            )

            prompt_input_ids = teacher_gen_prompt["input_ids"]       # (bs, prompt_len)
            prompt_attn_mask = teacher_gen_prompt["attention_mask"]  # (bs, prompt_len)

            temperature = float(OmegaConf.select(self.config, "teacher.rollout.temperature", default=0.7))
            top_p = float(OmegaConf.select(self.config, "teacher.rollout.top_p", default=0.9))
            gen_sampling_params = {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": cfg.max_cot_len,
            }

            assert self.teacher_async_rollout_manager is not None, (
                "teacher_async_rollout_manager must be initialised for sdpo_cot CoT generation"
            )
            self.teacher_async_rollout_manager.wake_up()

            server_handles = self.teacher_async_rollout_manager.server_handles
            refs = []
            for i in range(bs):
                mask = prompt_attn_mask[i].bool()
                prompt_ids_i = prompt_input_ids[i][mask].tolist()
                for j in range(k):
                    server = server_handles[(i * k + j) % len(server_handles)]
                    refs.append(
                        server.generate.remote(
                            prompt_ids=prompt_ids_i,
                            sampling_params=dict(gen_sampling_params),
                            request_id=uuid.uuid4().hex,
                        )
                    )
            token_outputs = ray.get(refs)

            self.teacher_async_rollout_manager.sleep()

            # Build fixed-size CoT response tensors: (bs*k, max_cot_len)
            pad_id = self.tokenizer.pad_token_id or 0
            max_resp = cfg.max_cot_len
            responses_t = torch.full((bs * k, max_resp), pad_id, dtype=torch.long)
            response_mask_t = torch.zeros(bs * k, max_resp, dtype=torch.long)
            for idx, tok_out in enumerate(token_outputs):
                resp = tok_out.token_ids[:max_resp]
                rlen = len(resp)
                responses_t[idx, :rlen] = torch.tensor(resp, dtype=torch.long)
                response_mask_t[idx, :rlen] = 1

            # Decode all bs*k CoT texts
            teacher_cot_texts = [
                self.tokenizer.decode(responses_t[idx], skip_special_tokens=True)
                for idx in range(bs * k)
            ]

            # Execute teacher solutions to get execution rewards (bs, k)
            from verl.utils.reward_score.feedback import compute_score as _score_fn
            data_sources = batch.non_tensor_batch.get("data_source", None)
            extra_infos = batch.non_tensor_batch.get("extra_info", None)

            teacher_exec_rewards = torch.zeros(bs, k, dtype=torch.float32)
            for i in range(bs):
                ds = data_sources[i] if data_sources is not None else ""
                gt = ground_truths[i]
                ei = extra_infos[i] if extra_infos is not None else {}
                for j in range(k):
                    idx = i * k + j
                    try:
                        result = _score_fn(ds, teacher_cot_texts[idx], gt, ei)
                        teacher_exec_rewards[i, j] = float(result.get("score", 0.0))
                    except Exception:
                        teacher_exec_rewards[i, j] = 0.0

            # Select distillation target per sample based on distill_mode
            # selected_j[i] = chosen CoT index j for sample i; -1 means no distillation
            selected_j = torch.full((bs,), -1, dtype=torch.long)
            if cfg.distill_mode == "correct_only":
                for i in range(bs):
                    correct_js = (teacher_exec_rewards[i] >= 1.0).nonzero(as_tuple=True)[0]
                    if len(correct_js) > 0:
                        selected_j[i] = correct_js[torch.randint(len(correct_js), (1,)).item()].item()
            else:  # "always_distill"
                for i in range(bs):
                    max_reward = teacher_exec_rewards[i].max()
                    best_js = (teacher_exec_rewards[i] >= max_reward).nonzero(as_tuple=True)[0]
                    selected_j[i] = best_js[torch.randint(len(best_js), (1,)).item()].item()

            # Build reprompts for selected CoTs: [prompt + teacher_solution + env_feedback]
            reprompt_messages = []
            for i in range(bs):
                j = selected_j[i].item()
                if j == -1:
                    j_use = 0  # dummy (mask will be 0, log probs won't be used)
                else:
                    j_use = j
                idx = i * k + j_use

                sys_msgs = batch.non_tensor_batch["raw_prompt"][i][:-1]
                teacher_sol = teacher_cot_texts[idx]
                fb = env_feedbacks[i]

                reprompt_parts = [
                    f"{prompt_texts[i]}\n\nHere is a corrected solution:\n{teacher_sol}"
                ]
                if fb and fb != "(No test feedback available)":
                    reprompt_parts.append(f"Test execution result:\n{fb}")
                reprompt_parts.append("Correctly solve the original question.")
                reprompt_content = "\n\n".join(reprompt_parts)
                reprompt_messages.append(sys_msgs + [{"role": "user", "content": reprompt_content}])

            student_enable_thinking = (
                self.config.data.apply_chat_template_kwargs.get("enable_thinking", True)
                if self.config.data.apply_chat_template_kwargs
                else True
            )
            reprompt_tokenized = self.tokenizer.apply_chat_template(
                reprompt_messages,
                tokenize=True, return_tensors="pt", return_dict=True,
                continue_final_message=False, add_generation_prompt=True,
                enable_thinking=student_enable_thinking,
                max_length=cfg.max_reprompt_len, padding=True, truncation=True,
            )
            reprompt_ids = reprompt_tokenized["input_ids"]        # (bs, reprompt_len)
            reprompt_attn = reprompt_tokenized["attention_mask"]  # (bs, reprompt_len)

            student_response = batch.batch["responses"].cpu()
            student_resp_mask = batch.batch["response_mask"].cpu()

            teacher_distill_ids = torch.cat([reprompt_ids, student_response], dim=1)
            teacher_distill_attn = torch.cat([reprompt_attn, student_resp_mask], dim=1)

            teacher_compute_batch = DataProto.from_dict(tensors={
                "input_ids": teacher_distill_ids,
                "attention_mask": teacher_distill_attn,
                "position_ids": compute_position_id_with_mask(teacher_distill_attn),
                "responses": student_response,
                "response_mask": student_resp_mask,
            })
            teacher_compute_batch.meta_info["temperature"] = 1.0
            teacher_compute_batch.meta_info["pad_token_id"] = self.tokenizer.pad_token_id

            teacher_log_prob_output = self.teacher_wg.compute_log_prob(teacher_compute_batch)
            teacher_log_probs_selected = teacher_log_prob_output.batch["old_log_probs"]  # (bs, resp_len)

            # Build outer-loop training tensors for all bs*k CoTs
            prompt_input_ids_rep = teacher_gen_prompt["input_ids"].repeat_interleave(k, dim=0)
            prompt_attn_mask_rep = teacher_gen_prompt["attention_mask"].repeat_interleave(k, dim=0)
            full_input_ids = torch.cat([prompt_input_ids_rep, responses_t], dim=1)
            full_attn_mask = torch.cat([prompt_attn_mask_rep, response_mask_t], dim=1)

            # Self-distillation mask: 1 if selected_j[i] != -1
            self_distillation_mask = (selected_j >= 0).float()  # (bs,)

            n_distill = self_distillation_mask.sum().item()
            n_teacher_correct = (teacher_exec_rewards.max(dim=1).values >= 1.0).sum().item()
            metrics = {
                "cot_teacher/cot_len_mean": response_mask_t.float().sum(-1).mean().item(),
                "cot_teacher/teacher_rollout_k": k,
                "cot_teacher/teacher_exec_reward_mean": teacher_exec_rewards.mean().item(),
                "cot_teacher/teacher_exec_correct_fraction": n_teacher_correct / max(bs, 1),
                "cot_teacher/distill_fraction": n_distill / max(bs, 1),
            }

            # Store teacher prompts for logging
            teacher_prompt_texts = [msgs[-1]["content"] for msgs in messages]

            # Package results
            cot_data = DataProto.from_dict(tensors={
                "cot_responses": responses_t,
                "cot_response_mask": response_mask_t,
                "cot_input_ids": full_input_ids,
                "cot_attention_mask": full_attn_mask,
            })
            cot_data.meta_info["teacher_log_probs_selected"] = teacher_log_probs_selected  # (bs, resp_len)
            cot_data.meta_info["teacher_log_probs_per_cot"] = None  # not used in repair mode
            cot_data.meta_info["student_resp_mask"] = student_resp_mask
            cot_data.meta_info["teacher_rollout_k"] = k
            cot_data.meta_info["original_batch_size"] = bs
            cot_data.meta_info["teacher_exec_rewards"] = teacher_exec_rewards  # (bs, k) float
            cot_data.meta_info["self_distillation_mask"] = self_distillation_mask  # (bs,)
            cot_data.meta_info["selected_j"] = selected_j  # (bs,)
            cot_data.meta_info["use_repair_teacher"] = True
            # Legacy fields so _save_rollout_samples and _build_cot_distill_batch don't crash
            cot_data.meta_info["raw_rewards"] = teacher_exec_rewards  # (bs, k)
            cot_data.meta_info["extraction_success"] = (teacher_exec_rewards >= 1.0)  # (bs, k) bool

            cot_data.non_tensor_batch["teacher_prompt_texts"] = np.array(teacher_prompt_texts, dtype=object)
            cot_data.non_tensor_batch["ground_truths"] = np.array(ground_truths, dtype=object)
            cot_data.non_tensor_batch["env_feedbacks"] = np.array(env_feedbacks, dtype=object)
            # For rollout logging: one CoT text per sample (the selected one, or j=0 if none)
            first_cot_texts = [
                teacher_cot_texts[i * k + max(selected_j[i].item(), 0)]
                for i in range(bs)
            ]
            cot_data.non_tensor_batch["teacher_cot_texts"] = np.array(first_cot_texts, dtype=object)
            cot_data.non_tensor_batch["teacher_cot_texts_all"] = np.array(teacher_cot_texts, dtype=object)

            return cot_data, metrics
            # END OF REPAIR-TEACHER BRANCH

        else:
            # === ORIGINAL CoT-TEACHER MODE ===
            # Build teacher generation prompts via cot_template (one per student response).
            # All format variables are passed; unused ones are silently ignored by Python .format().
            messages = []
            for i in range(bs):
                template = cfg.reward_signal_template if cfg.include_reward_signal else cfg.cot_template
                success_ex = success_example_texts[i]
                success_example_section = (
                    f"\n\nA correct solution for reference:\n{success_ex}" if success_ex else ""
                )
                cot_text = template.format(
                    prompt=prompt_texts[i],
                    response=response_texts[i],
                    reward=rewards_list[i],
                    ground_truth=ground_truths[i],
                    env_feedback=env_feedbacks[i],
                    success_example=success_example_section,
                )
                sys_msgs = batch.non_tensor_batch["raw_prompt"][i][:-1]
                messages.append(sys_msgs + [{"role": "user", "content": cot_text}])

            # Teacher CoT generation: always disable thinking to avoid wasting token budget
            # on <think> blocks before reaching the required <feedback> tags.
            teacher_gen_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
                continue_final_message=False,
                add_generation_prompt=True,
                enable_thinking=False,
                max_length=cfg.max_cot_len,
                padding=True,
                truncation=True,
            )

            # Generate k CoTs per sample via teacher vLLM (bs*k total generations).
            # Direct vLLM server calls bypass AgentLoopManager to avoid re-tokenization issues.
            prompt_input_ids = teacher_gen_prompt["input_ids"]       # (bs, prompt_len)
            prompt_attn_mask = teacher_gen_prompt["attention_mask"]  # (bs, prompt_len)

            temperature = float(OmegaConf.select(self.config, "teacher.rollout.temperature", default=0.7))
            top_p = float(OmegaConf.select(self.config, "teacher.rollout.top_p", default=0.9))
            gen_sampling_params = {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": cfg.max_cot_len,
            }

            assert self.teacher_async_rollout_manager is not None, (
                "teacher_async_rollout_manager must be initialised for sdpo_cot CoT generation"
            )
            self.teacher_async_rollout_manager.wake_up()

            server_handles = self.teacher_async_rollout_manager.server_handles
            refs = []
            for i in range(bs):
                # Strip left-padding before sending to vLLM
                mask = prompt_attn_mask[i].bool()
                prompt_ids_i = prompt_input_ids[i][mask].tolist()
                for j in range(k):
                    server = server_handles[(i * k + j) % len(server_handles)]
                    refs.append(
                        server.generate.remote(
                            prompt_ids=prompt_ids_i,
                            sampling_params=dict(gen_sampling_params),
                            request_id=uuid.uuid4().hex,
                        )
                    )
            token_outputs = ray.get(refs)  # list[TokenOutput], bs*k items (order: i=0,j=0..k-1, i=1,j=0..k-1, ...)

            self.teacher_async_rollout_manager.sleep()

            # Build fixed-size CoT response tensors: (bs*k, max_cot_len)
            pad_id = self.tokenizer.pad_token_id or 0
            max_resp = cfg.max_cot_len
            responses_t = torch.full((bs * k, max_resp), pad_id, dtype=torch.long)
            response_mask_t = torch.zeros(bs * k, max_resp, dtype=torch.long)
            for idx, tok_out in enumerate(token_outputs):
                resp = tok_out.token_ids[:max_resp]
                rlen = len(resp)
                responses_t[idx, :rlen] = torch.tensor(resp, dtype=torch.long)
                response_mask_t[idx, :rlen] = 1

            # Decode all bs*k CoT texts
            teacher_cot_texts = [
                self.tokenizer.decode(responses_t[idx], skip_special_tokens=True)
                for idx in range(bs * k)
            ]

            # Extract structured <feedback>...</feedback> from each CoT.
            # CoTs that fail extraction are excluded from inner-loop distillation (mask=0)
            # and receive reward=0.0 in the outer-loop RL signal.
            import re as _re
            _PLACEHOLDER_FRAGMENTS = [
                "your concise review and guidance here",
                "[your concise",
                "concise review and guidance here",
            ]
            def _extract_feedback(text: str):
                m = _re.search(r'<feedback>(.*?)</feedback>', text, _re.DOTALL | _re.IGNORECASE)
                if m:
                    content = m.group(1).strip()
                    # Reject if too short or if the model just echoed the template placeholder
                    if len(content) < 20:
                        return None
                    low = content.lower()
                    if any(p in low for p in _PLACEHOLDER_FRAGMENTS):
                        return None
                    # Reject if the extracted content appears again after the first </feedback>
                    # (indicates repetitive looping generation)
                    tail = text[m.end():]
                    if content.lower()[:80] in tail.lower():
                        return None
                    return content
                return None

            extracted_feedbacks = [_extract_feedback(t) for t in teacher_cot_texts]
            extraction_success = [f is not None for f in extracted_feedbacks]  # (bs*k,)
            n_extracted = sum(extraction_success)
            successfully_extracted_ratio = n_extracted / max(bs * k, 1)

            # Build bs*k reprompt messages: [prompt_i + CoT_{i,j} + student_response_i]
            student_response = batch.batch["responses"].cpu()    # (bs, resp_len)
            student_resp_mask = batch.batch["response_mask"].cpu()  # (bs, resp_len)

            # Determine task type from data_source to adjust reprompt wording.
            data_sources = batch.non_tensor_batch.get("data_source", None)
            _first_source = data_sources[0] if data_sources is not None and len(data_sources) > 0 else ""
            _is_code_task = isinstance(_first_source, str) and any(
                kw in _first_source.lower() for kw in ("code", "livecodebench", "humaneval")
            )

            reprompt_messages = []
            for i in range(bs):
                for j in range(k):
                    idx = i * k + j
                    sys_msgs = batch.non_tensor_batch["raw_prompt"][i][:-1]
                    # Use the extracted <feedback> block for cleaner reprompt when available
                    cot_for_reprompt = extracted_feedbacks[idx] if extraction_success[idx] else teacher_cot_texts[idx]
                    if _is_code_task:
                        reprompt_content = (
                            f"{prompt_texts[i]}\n\n"
                            f"Here is a review and guidance for your solution:\n{cot_for_reprompt}\n\n"
                            f"Correctly solve the original question."
                        )
                    else:
                        reprompt_content = (
                            f"{prompt_texts[i]}\n\n"
                            f"Here is a review and guidance for this problem:\n{cot_for_reprompt}\n\n"
                            f"Correctly solve the original question."
                        )
                    reprompt_messages.append(sys_msgs + [{"role": "user", "content": reprompt_content}])

            student_enable_thinking = (
                self.config.data.apply_chat_template_kwargs.get("enable_thinking", True)
                if self.config.data.apply_chat_template_kwargs
                else True
            )
            reprompt_tokenized = self.tokenizer.apply_chat_template(
                reprompt_messages,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
                continue_final_message=False,
                add_generation_prompt=True,
                enable_thinking=student_enable_thinking,
                max_length=cfg.max_reprompt_len,
                padding=True,
                truncation=True,
            )
            reprompt_ids = reprompt_tokenized["input_ids"]        # (bs*k, reprompt_len)
            reprompt_attn = reprompt_tokenized["attention_mask"]  # (bs*k, reprompt_len)

            # Repeat student responses k times to match bs*k reprompt batch
            student_resp_rep = student_response.repeat_interleave(k, dim=0)   # (bs*k, resp_len)
            student_mask_rep = student_resp_mask.repeat_interleave(k, dim=0)  # (bs*k, resp_len)

            teacher_distill_ids = torch.cat([reprompt_ids, student_resp_rep], dim=1)    # (bs*k, reprompt+resp)
            teacher_distill_attn = torch.cat([reprompt_attn, student_mask_rep], dim=1)  # (bs*k, reprompt+resp)

            teacher_compute_batch = DataProto.from_dict(
                tensors={
                    "input_ids": teacher_distill_ids,
                    "attention_mask": teacher_distill_attn,
                    "position_ids": compute_position_id_with_mask(teacher_distill_attn),
                    "responses": student_resp_rep,
                    "response_mask": student_mask_rep,
                }
            )
            teacher_compute_batch.meta_info["temperature"] = 1.0
            teacher_compute_batch.meta_info["pad_token_id"] = self.tokenizer.pad_token_id

            # Compute log P_teacher(student_response | prompt + CoT_j) for all bs*k pairs
            teacher_log_prob_output = self.teacher_wg.compute_log_prob(teacher_compute_batch)
            teacher_log_probs_per_cot = teacher_log_prob_output.batch["old_log_probs"]  # (bs*k, resp_len)

            # Average over k for inner loop: (bs, resp_len)
            teacher_log_probs_avg = teacher_log_probs_per_cot.view(bs, k, -1).mean(dim=1)  # (bs, resp_len)

            # cot_input_ids for outer loop = [cot_prompt + CoT] (bs*k,)
            prompt_input_ids_rep = prompt_input_ids.repeat_interleave(k, dim=0)  # (bs*k, prompt_len)
            prompt_attn_mask_rep = prompt_attn_mask.repeat_interleave(k, dim=0)  # (bs*k, prompt_len)
            full_input_ids = torch.cat([prompt_input_ids_rep, responses_t], dim=1)   # (bs*k, prompt+cot)
            full_attn_mask = torch.cat([prompt_attn_mask_rep, response_mask_t], dim=1)  # (bs*k, prompt+cot)

            metrics = {
                "cot_teacher/cot_len_mean": response_mask_t.float().sum(-1).mean().item(),
                "cot_teacher/teacher_rollout_k": k,
                "cot_teacher/successfully_extracted": successfully_extracted_ratio,
            }

            # batch tensors are (bs*k,); per-bs and averaged data go in meta_info
            cot_data = DataProto.from_dict(
                tensors={
                    "cot_responses": responses_t,        # (bs*k, cot_len)
                    "cot_response_mask": response_mask_t, # (bs*k, cot_len)
                    "cot_input_ids": full_input_ids,      # (bs*k, prompt+cot)
                    "cot_attention_mask": full_attn_mask,  # (bs*k, prompt+cot)
                }
            )
            cot_data.meta_info["teacher_log_probs_avg"] = teacher_log_probs_avg      # (bs, resp_len)
            cot_data.meta_info["teacher_log_probs_per_cot"] = teacher_log_probs_per_cot  # (bs*k, resp_len)
            cot_data.meta_info["student_resp_mask"] = student_resp_mask              # (bs, resp_len)
            cot_data.meta_info["teacher_rollout_k"] = k
            cot_data.meta_info["original_batch_size"] = bs

            # Pre-compute per-CoT min-max normalized rewards (bs, k) for rollout logging and outer loop.
            # raw_reward[i,j] ∈ [0,1]: relative quality of CoT j among the k CoTs for sample i.
            # CoTs that failed <feedback> extraction are forced to 0.0 regardless of log prob.
            # Normalization is performed only among successfully extracted CoTs within each group.
            sample_rewards = reward_tensor.sum(-1)  # (bs,)
            success_threshold = 0.5
            resp_mask_rep = student_resp_mask.repeat_interleave(k, dim=0).float()          # (bs*k, resp_len)
            seq_lp = (teacher_log_probs_per_cot * resp_mask_rep).sum(dim=1).view(bs, k)   # (bs, k)
            extraction_success_t = torch.tensor(extraction_success, dtype=torch.bool).view(bs, k)  # (bs, k)
            raw_rewards = torch.zeros(bs, k, dtype=torch.float32)

            cot_reward_mode = cfg.cot_reward_mode  # "log_prob" | "prob_ratio" | "reverse_kl"

            if cot_reward_mode in ("prob_ratio", "reverse_kl"):
                # Both modes need student baseline log probs: log P_student(response | prompt)
                student_old_lp = batch.batch["old_log_probs"].cpu()  # (bs, resp_len)
                n_resp_tokens = student_resp_mask.float().sum(dim=1).clamp(min=1.0)  # (bs,)
                student_seq_lp = (student_old_lp * student_resp_mask.float()).sum(dim=1)  # (bs,)

            if cot_reward_mode == "prob_ratio":
                # ratio[i,j] = exp(log P_teacher(resp|prompt+CoT_j) - log P_student(resp|prompt))
                # If student correct: higher ratio → better CoT → normalize to [0,1]
                # If student wrong:   higher ratio → worse CoT → normalize and apply (1-x)
                ratio = torch.exp(seq_lp - student_seq_lp.unsqueeze(1))  # (bs, k)
                for _i in range(bs):
                    success_mask_i = extraction_success_t[_i]
                    n_ok = success_mask_i.sum().item()
                    if n_ok == 0:
                        pass
                    elif n_ok == 1:
                        raw_rewards[_i][success_mask_i] = 1.0
                    else:
                        vals_ok = ratio[_i][success_mask_i]
                        v_min, v_max = vals_ok.min(), vals_ok.max()
                        normalized = (vals_ok - v_min) / (v_max - v_min + 1e-8)
                        if sample_rewards[_i] >= success_threshold:
                            raw_rewards[_i][success_mask_i] = normalized
                        else:
                            raw_rewards[_i][success_mask_i] = 1.0 - normalized

            elif cot_reward_mode == "reverse_kl":
                # kl_approx[i,j] ≈ mean_t[log P_student(t) - log P_teacher(t|CoT_j)]
                # = (student_seq_lp[i] - seq_lp[i,j]) / n_tokens[i]
                # If student correct: low KL → good CoT → normalize and apply (1-x)
                # If student wrong:   high KL → good CoT (push distribution change) → normalize directly
                teacher_seq_lp_mean = seq_lp / n_resp_tokens.unsqueeze(1)  # (bs, k)
                student_seq_lp_mean = student_seq_lp / n_resp_tokens       # (bs,)
                kl_approx = student_seq_lp_mean.unsqueeze(1) - teacher_seq_lp_mean  # (bs, k)
                for _i in range(bs):
                    success_mask_i = extraction_success_t[_i]
                    n_ok = success_mask_i.sum().item()
                    if n_ok == 0:
                        pass
                    elif n_ok == 1:
                        raw_rewards[_i][success_mask_i] = 1.0
                    else:
                        vals_ok = kl_approx[_i][success_mask_i]
                        v_min, v_max = vals_ok.min(), vals_ok.max()
                        normalized = (vals_ok - v_min) / (v_max - v_min + 1e-8)
                        if sample_rewards[_i] >= success_threshold:
                            raw_rewards[_i][success_mask_i] = 1.0 - normalized
                        else:
                            raw_rewards[_i][success_mask_i] = normalized

            else:  # "log_prob" (default)
                for _i in range(bs):
                    success_mask_i = extraction_success_t[_i]  # (k,) bool
                    n_ok = success_mask_i.sum().item()
                    if n_ok == 0:
                        # All failed: leave raw_rewards[_i] as 0.0
                        pass
                    elif n_ok == 1:
                        # Single success: give it 1.0 (no relative comparison possible)
                        raw_rewards[_i][success_mask_i] = 1.0
                    else:
                        # Multiple successes: normalize only among them; failed remain 0.0
                        vals = seq_lp[_i].float() if sample_rewards[_i] >= success_threshold else -seq_lp[_i].float()
                        vals_ok = vals[success_mask_i]
                        v_min, v_max = vals_ok.min(), vals_ok.max()
                        normalized = (vals_ok - v_min) / (v_max - v_min + 1e-8)
                        raw_rewards[_i][success_mask_i] = normalized
            cot_data.meta_info["raw_rewards"] = raw_rewards  # (bs, k), values in [0, 1]
            cot_data.meta_info["extraction_success"] = extraction_success_t  # (bs, k) bool

            # Store decoded texts for rollout logging: first CoT per sample (j=0) for concise logs
            teacher_prompt_texts = [msgs[-1]["content"] for msgs in messages]
            cot_data.non_tensor_batch["teacher_prompt_texts"] = np.array(teacher_prompt_texts, dtype=object)
            cot_data.non_tensor_batch["ground_truths"] = np.array(ground_truths, dtype=object)
            cot_data.non_tensor_batch["env_feedbacks"] = np.array(env_feedbacks, dtype=object)
            # Save first CoT per sample (index i*k+0) for _save_rollout_samples
            first_cot_texts = [teacher_cot_texts[i * k] for i in range(bs)]
            cot_data.non_tensor_batch["teacher_cot_texts"] = np.array(first_cot_texts, dtype=object)
            # Full bs*k CoT texts available for detailed logging if needed
            cot_data.non_tensor_batch["teacher_cot_texts_all"] = np.array(teacher_cot_texts, dtype=object)
            return cot_data, metrics

    def _save_student_rollout(
        self,
        batch: DataProto,
        reward_tensor: torch.Tensor,
        reward_extra_infos_dict: Optional[dict],
    ) -> None:
        """Save student rollout responses to rollout_sample/{exp_name}/step_{N}.jsonl.

        Each line is one student sample with prompt, response, reward, and any extra reward info.
        The file is appended if it already exists (unlikely, but safe).
        """
        import json, os

        exp_name = self.config.trainer.get("experiment_name", "default")
        save_dir = os.path.join("rollout_sample", exp_name)
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"step_{self.global_steps}.jsonl")

        bs = batch.batch["responses"].shape[0]
        rewards_per_sample = reward_tensor.sum(-1).tolist()  # (bs,)

        raw_prompts = batch.non_tensor_batch.get("raw_prompt", None)
        uids = batch.non_tensor_batch.get("uid", None)
        data_sources = batch.non_tensor_batch.get("data_source", None)

        # Build per-sample extra info (e.g. score, exec_reward, pass_rate, …)
        extra_keys = list(reward_extra_infos_dict.keys()) if reward_extra_infos_dict else []

        with open(path, "w", encoding="utf-8") as f:
            for i in range(bs):
                prompt_text = raw_prompts[i][-1]["content"] if raw_prompts is not None else ""
                response_text = self.tokenizer.decode(
                    batch.batch["responses"][i], skip_special_tokens=True
                )
                record = {
                    "step": self.global_steps,
                    "sample_idx": i,
                    "uid": uids[i] if uids is not None else None,
                    "data_source": data_sources[i] if data_sources is not None else None,
                    "prompt": prompt_text,
                    "response": response_text,
                    "reward": rewards_per_sample[i],
                }
                for key in extra_keys:
                    arr = reward_extra_infos_dict[key]
                    record[key] = arr[i] if i < len(arr) else None
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _save_rollout_samples(
        self,
        batch: DataProto,
        reward_tensor: torch.Tensor,
        cot_data: DataProto,
    ) -> None:
        """Save rollout samples to rollout_sample/step_N.jsonl for debugging.

        Each line corresponds to one (student_response, teacher_CoT) pair. For k CoTs per
        student response, each student sample i produces k lines with teacher_sample_idx 0..k-1.
        Layout: step, student_sample_idx, teacher_sample_idx, student_prompt, student_response,
                reward, teacher_prompt, teacher_cot.
        """
        import json, os

        exp_name = self.config.trainer.get("experiment_name", "default")
        save_dir = os.path.join("rollout_sample", exp_name)
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"step_{self.global_steps}.jsonl")

        bs = cot_data.meta_info["original_batch_size"]
        k = cot_data.meta_info["teacher_rollout_k"]
        rewards = reward_tensor.sum(-1).tolist()  # (bs,)

        student_prompts = [msgs[-1]["content"] for msgs in batch.non_tensor_batch["raw_prompt"]]
        student_responses = [
            self.tokenizer.decode(batch.batch["responses"][i], skip_special_tokens=True)
            for i in range(bs)
        ]
        # teacher_prompt_texts: (bs,) — same prompt template for all k CoTs of sample i
        teacher_prompts = cot_data.non_tensor_batch["teacher_prompt_texts"].tolist()
        # teacher_cot_texts_all: (bs*k,) — all k CoTs, layout [i*k + j] for sample i, cot j
        teacher_cots_all = cot_data.non_tensor_batch["teacher_cot_texts_all"].tolist()
        env_feedbacks_arr = cot_data.non_tensor_batch.get("env_feedbacks", None)
        env_feedbacks_list = env_feedbacks_arr.tolist() if env_feedbacks_arr is not None else [None] * bs
        # raw_rewards: (bs, k) min-max normalized per-CoT reward, pre-computed in _generate_teacher_cot
        raw_rewards = cot_data.meta_info.get("raw_rewards")  # may be None if not sdpo_cot
        extraction_success_t = cot_data.meta_info.get("extraction_success")  # (bs, k) bool tensor

        with open(path, "w", encoding="utf-8") as f:
            for i in range(bs):
                for j in range(k):
                    extracted = bool(extraction_success_t[i, j].item()) if extraction_success_t is not None else None
                    record = {
                        "step": self.global_steps,
                        "student_sample_idx": i,
                        "teacher_sample_idx": j,
                        "student_prompt": student_prompts[i],
                        "student_response": student_responses[i],
                        "reward": rewards[i],
                        "env_feedback": env_feedbacks_list[i],
                        "teacher_prompt": teacher_prompts[i],
                        "teacher_cot": teacher_cots_all[i * k + j],
                        "feedback_extracted": extracted,
                        "teacher_reward": float(raw_rewards[i, j]) if raw_rewards is not None else None,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _build_cot_distill_batch(
        self,
        batch: DataProto,
        cot_data: DataProto,
    ) -> tuple[DataProto, dict, int]:
        """Build student distillation batch from teacher CoT data.

        Two modes (controlled by cfg.use_all_k_cot):
        - False (default): average k teacher log probs → (bs, resp_len), one distill update.
          Returns expand_k=1 so training loop uses batch unchanged.
        - True: use all k teacher log probs → (bs*k, resp_len), k distill updates.
          Returns expand_k=k so training loop expands batch via repeat_interleave before union.

        Returns:
            distill_batch: DataProto with teacher_log_probs and self_distillation_mask
            metrics: dict
            expand_k: int — 1 for avg mode, k for all-k mode
        """
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.config.actor import CoTTeacherConfig
        _cot_raw = OmegaConf.to_container(self.config.actor_rollout_ref.actor, resolve=True, throw_on_missing=False)
        cfg = omega_conf_to_dataclass(_cot_raw.get("cot_teacher", {}), CoTTeacherConfig)

        # Repair-teacher mode: teacher_log_probs and mask already selected
        if cot_data.meta_info.get("use_repair_teacher", False):
            teacher_log_probs = cot_data.meta_info["teacher_log_probs_selected"]  # (bs, resp_len)
            self_distillation_mask = cot_data.meta_info["self_distillation_mask"]   # (bs,)
            metrics = {
                "self_distillation/reprompt_sample_fraction": self_distillation_mask.mean().item(),
                "self_distillation/inner_loop_expand_k": 1,
            }
            return DataProto.from_dict(tensors={
                "teacher_log_probs": teacher_log_probs,
                "self_distillation_mask": self_distillation_mask,
            }), metrics, 1

        bs = cot_data.meta_info["original_batch_size"]
        k = cot_data.meta_info["teacher_rollout_k"]

        if cfg.use_all_k_cot and k > 1:
            # Use all k CoTs: student batch will be expanded k times by caller.
            # CoTs that failed <feedback> extraction are masked out (self_distillation_mask=0)
            # so they contribute zero distillation loss in the inner loop.
            teacher_log_probs = cot_data.meta_info["teacher_log_probs_per_cot"]  # (bs*k, resp_len)
            extraction_success_t = cot_data.meta_info.get("extraction_success")  # (bs, k) bool
            if extraction_success_t is not None:
                self_distillation_mask = extraction_success_t.view(bs * k).float()  # 1.0=ok, 0.0=failed
            else:
                self_distillation_mask = torch.ones(bs * k, dtype=torch.float32)
            expand_k = k
        else:
            # Use averaged log probs: one distill update per student response.
            # Average only over successfully extracted CoTs; if none succeeded, mask out entirely.
            extraction_success_t = cot_data.meta_info.get("extraction_success")  # (bs, k) bool
            if extraction_success_t is not None:
                # Weighted average: only successful CoTs contribute
                per_cot = cot_data.meta_info["teacher_log_probs_per_cot"]  # (bs*k, resp_len)
                per_cot_v = per_cot.view(bs, k, -1)                        # (bs, k, resp_len)
                mask_f = extraction_success_t.float().unsqueeze(-1)         # (bs, k, 1)
                n_ok = mask_f.sum(dim=1).clamp(min=1)                       # (bs, 1)
                teacher_log_probs = (per_cot_v * mask_f).sum(dim=1) / n_ok # (bs, resp_len)
                # Mark sample as masked if zero CoTs succeeded
                sample_ok = extraction_success_t.any(dim=1).float()         # (bs,)
                self_distillation_mask = sample_ok
            else:
                teacher_log_probs = cot_data.meta_info["teacher_log_probs_avg"]  # (bs, resp_len)
                self_distillation_mask = torch.ones(bs, dtype=torch.float32)
            expand_k = 1

        metrics = {
            "self_distillation/reprompt_sample_fraction": 1.0,
            "self_distillation/inner_loop_expand_k": expand_k,
        }

        return DataProto.from_dict(
            tensors={
                "teacher_log_probs": teacher_log_probs,
                "self_distillation_mask": self_distillation_mask,
            }
        ), metrics, expand_k

    def _outer_loop_teacher_update(
        self,
        cot_data: DataProto,
        current_avg_reward: float,
        reward_tensor: torch.Tensor,
    ) -> dict:
        """Run outer-loop GRPO update for the teacher.

        For each student response i, teacher generated k CoTs. We compute per-CoT
        rewards based on log P_teacher(student_response | prompt + CoT_j):
          - If student was correct (reward >= threshold): raw_j = log P (higher is better)
          - If student was wrong  (reward < threshold):  raw_j = -log P (higher = more distance)
        Each group of k values is min-max normalized to [0, 1], then GRPO advantage is
        applied: advantage_j = (normalized_j - mean) / (std + eps).

        This gives per-CoT gradients that encourage the teacher to generate CoTs that
        better guide the student toward correct answers.
        """
        bs = cot_data.meta_info["original_batch_size"]
        k = cot_data.meta_info["teacher_rollout_k"]

        use_repair = cot_data.meta_info.get("use_repair_teacher", False)
        if use_repair:
            # GRPO on teacher using execution rewards
            teacher_exec_rewards = cot_data.meta_info["teacher_exec_rewards"]  # (bs, k)
            # GRPO advantages: normalize within each sample's k CoTs
            group_mean = teacher_exec_rewards.mean(dim=1, keepdim=True)
            group_std = teacher_exec_rewards.std(dim=1, keepdim=True)
            advantages = (teacher_exec_rewards - group_mean) / (group_std + 1e-8)  # (bs, k)
            advantages = advantages.view(bs * k)
            raw_rewards = teacher_exec_rewards
            seq_lp = torch.zeros(bs, k)  # placeholder for metrics
        else:
            # Reuse raw_rewards pre-computed in _generate_teacher_cot (bs, k), values in [0, 1]
            teacher_log_probs_per_cot = cot_data.meta_info["teacher_log_probs_per_cot"]  # (bs*k, resp_len)
            student_resp_mask = cot_data.meta_info["student_resp_mask"]                  # (bs, resp_len)
            resp_mask_rep = student_resp_mask.repeat_interleave(k, dim=0).float()
            seq_lp = (teacher_log_probs_per_cot * resp_mask_rep).sum(dim=1).view(bs, k)
            raw_rewards = cot_data.meta_info["raw_rewards"]  # (bs, k), pre-computed

            # GRPO advantage: subtract group mean, divide by group std
            group_mean = raw_rewards.mean(dim=1, keepdim=True)   # (bs, 1)
            group_std = raw_rewards.std(dim=1, keepdim=True)      # (bs, 1)
            advantages = (raw_rewards - group_mean) / (group_std + 1e-8)  # (bs, k)
            advantages = advantages.view(bs * k)                           # (bs*k,)

        # Build teacher training batch (bs*k,)
        cot_input_ids = cot_data.batch["cot_input_ids"]          # (bs*k, prompt+cot)
        cot_attention_mask = cot_data.batch["cot_attention_mask"]  # (bs*k, prompt+cot)
        cot_responses = cot_data.batch["cot_responses"]            # (bs*k, cot_len)
        cot_response_mask = cot_data.batch["cot_response_mask"]    # (bs*k, cot_len)

        position_ids = compute_position_id_with_mask(cot_attention_mask)
        old_log_probs = torch.zeros_like(cot_response_mask, dtype=torch.float32)

        cot_train_batch = DataProto.from_dict(
            tensors={
                "input_ids": cot_input_ids,
                "attention_mask": cot_attention_mask,
                "position_ids": position_ids,
                "responses": cot_responses,
                "response_mask": cot_response_mask,
                "advantages": advantages,
                "old_log_probs": old_log_probs,
            }
        )
        cot_train_batch.meta_info["temperature"] = OmegaConf.select(
            self.config, "teacher.rollout.temperature", default=0.7
        )
        cot_train_batch.meta_info["pad_token_id"] = self.tokenizer.pad_token_id
        cot_train_batch.meta_info["global_token_num"] = torch.sum(cot_attention_mask, dim=-1).tolist()

        teacher_output = self.teacher_wg.update_actor(cot_train_batch)

        self._outer_loop_count += 1
        self.prev_batch_avg_reward = current_avg_reward

        outer_metrics = {
            "cot_teacher/outer_loop_count": self._outer_loop_count,
            "cot_teacher/advantage_mean": advantages.mean().item(),
            "cot_teacher/advantage_std": advantages.std().item(),
            "cot_teacher/advantage_min": advantages.min().item(),
            "cot_teacher/advantage_max": advantages.max().item(),
            "cot_teacher/raw_reward_mean": raw_rewards.mean().item(),
            "cot_teacher/seq_lp_mean": seq_lp.mean().item(),
        }
        if isinstance(teacher_output, DataProto) and teacher_output.meta_info.get("metrics"):
            outer_metrics.update(reduce_metrics(teacher_output.meta_info["metrics"]))
        return outer_metrics

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_model_keys = set({"data_source", "reward_model", "extra_info", "uid", "raw_prompt"}) & batch.non_tensor_batch.keys()

        # pop those keys for generation
        batch_keys_to_pop = []
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_model_keys
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        # For agent loop, we need reward model keys to compute score.
        if self.async_rollout_mode:
            gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _validate(self, merged: bool = False):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # Store original inputs
            input_ids = test_batch.batch["prompts"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            # evaluate using reward_function
            result = self._compute_or_extract_reward(test_batch, reward_fn=self.val_reward_fn, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            reward_extra_info = result.get("reward_extra_info", {})
            for key, values in reward_extra_info.items():
                if key not in reward_extra_infos_dict:
                    reward_extra_infos_dict[key] = []
                if isinstance(values, np.ndarray):
                    reward_extra_infos_dict[key].extend(values.tolist())
                else:
                    reward_extra_infos_dict[key].extend(values if isinstance(values, list) else [values])

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        if merged:
            print("_merge_validation_results validate result will be merged")
            return {
                "data_sources": data_source_lst,
                "sample_uids": sample_uids,
                "sample_turns": sample_turns,
                "reward_extra_infos_dict": reward_extra_infos_dict,
            }
        data_sources = np.concatenate(data_source_lst, axis=0)
        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def _val_metrics_update(self, data_sources, sample_uids, reward_extra_infos_dict, sample_turns):
        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        return metric_dict

    def _merge_validation_results(self, result_a, result_b):
        if result_a is None and result_b is None:
            return {}
        if result_a is None:
            result_a = {"data_sources": [], "sample_uids": [], "sample_turns": [], "reward_extra_infos_dict": {}}
        if result_b is None:
            result_b = {"data_sources": [], "sample_uids": [], "sample_turns": [], "reward_extra_infos_dict": {}}

        if not result_a.get("data_sources") and not result_b.get("data_sources"):
            return {}

        data_sources = np.concatenate(result_a["data_sources"] + result_b["data_sources"], axis=0)
        sample_uids = result_a["sample_uids"] + result_b["sample_uids"]
        sample_turns = result_a["sample_turns"] + result_b["sample_turns"]

        reward_extra_infos_dict = {}
        all_keys = set(result_a["reward_extra_infos_dict"].keys()) | set(result_b["reward_extra_infos_dict"].keys())
        for key in all_keys:
            list_a = result_a["reward_extra_infos_dict"].get(key, [])
            list_b = result_b["reward_extra_infos_dict"].get(key, [])
            reward_extra_infos_dict[key] = list_a + list_b

        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[actor_role],
                config=self.config.actor_rollout_ref,
                role=str(actor_role),
            )
            self.resource_pool_to_cls[resource_pool][str(actor_role)] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)

            from verl.workers.config import CriticConfig

            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)

            if self.use_legacy_worker_impl == "disable":
                # convert critic_cfg into TrainingWorkerConfig
                from verl.workers.engine_workers import TrainingWorkerConfig

                orig_critic_cfg = critic_cfg
                if orig_critic_cfg.strategy == "fsdp":
                    engine_config: FSDPEngineConfig = orig_critic_cfg.model.fsdp_config
                    engine_config.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
                    engine_config.max_token_len_per_gpu = critic_cfg.ppo_max_token_len_per_gpu
                else:
                    raise NotImplementedError(f"Unknown strategy {orig_critic_cfg.strategy=}")

                critic_cfg = TrainingWorkerConfig(
                    model_type="value_model",
                    model_config=orig_critic_cfg.model_config,
                    engine_config=engine_config,
                    optimizer_config=orig_critic_cfg.optim,
                    checkpoint_config=orig_critic_cfg.checkpoint,
                )

            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy and Role.RefPolicy in self.role_worker_mapping:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        # create teacher worker for SDPO-CoT (independent worker on separate GPUs)
        if Role.Teacher in self.role_worker_mapping:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Teacher)
            teacher_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.Teacher],
                config=self.config.teacher,
                # Use "actor_rollout" so teacher has both FSDP (update) and vLLM (generate_sequences)
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool][str(Role.Teacher)] = teacher_cls

        # create a reward model if reward_fn is None
        # for legacy discriminative reward model, we create a reward model worker here
        # for reward loop discriminative reward model, we create a reward loop manager here
        if not self.use_reward_loop:
            # legacy reward model only handle reward-model based scenario
            if self.use_rm:
                # we create a RM here
                resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
                rm_cls = RayClassWithInitArgs(
                    self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model
                )
                self.resource_pool_to_cls[resource_pool][str(Role.RewardModel)] = rm_cls
        else:
            # reward loop handle hybrid reward scenario (rule, disrm, genrm, ...)
            # Note: mode is always "async" since sync mode is deprecated
            can_reward_loop_parallelize = not self.use_rm or self.config.reward_model.enable_resource_pool
            # judge if we can asynchronously parallelize reward model with actor rollout
            # two condition that we can parallelize reward model with actor rollout:
            # 1. reward model is not enabled (rule-based reward can parallelize)
            # 2. reward model is enabled but extra resource pool is enabled
            # If we cannot parallelize, we should enable synchronous mode here, and launch a reward loop manager here
            # else for parallelize mode, we launch a reward worker for each rollout worker (in agent loop, not here)
            if not can_reward_loop_parallelize:
                from verl.experimental.reward_loop import RewardLoopManager

                self.config.reward_model.n_gpus_per_node = self.config.trainer.n_gpus_per_node
                resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
                self.reward_loop_manager = RewardLoopManager(
                    config=self.config,
                    rm_resource_pool=resource_pool,
                )

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            if self.use_legacy_worker_impl == "disable":
                self.critic_wg.reset()
                # assign critic loss
                from functools import partial

                from verl.workers.utils.losses import value_loss

                value_loss_ = partial(value_loss, config=orig_critic_cfg)
                self.critic_wg.set_loss_fn(value_loss_)
            else:
                self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            if str(Role.RefPolicy) in all_wg:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                # Model engine: ActorRolloutRefWorker
                assert str(Role.ActorRolloutRef) in all_wg, f"{all_wg.keys()=}"
                self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        self.rm_wg = None
        # initalization of rm_wg will be deprecated in the future
        if self.use_rm and not self.use_reward_loop:
            self.rm_wg = all_wg[str(Role.RewardModel)]
            self.rm_wg.init_model()

        # initialize teacher worker for SDPO-CoT
        if Role.Teacher in self.role_worker_mapping and str(Role.Teacher) in all_wg:
            self.teacher_wg = all_wg[str(Role.Teacher)]
            self.teacher_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()

        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        # create async rollout manager and request scheduler
        # Note: mode is always "async" since sync mode is deprecated
        self.async_rollout_mode = True

        # Support custom AgentLoopManager via config
        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            AgentLoopManager = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            from verl.experimental.agent_loop import AgentLoopManager

        if self.config.reward_model.enable and self.config.reward_model.enable_resource_pool:
            rm_resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
        else:
            rm_resource_pool = None

        self.async_rollout_manager = AgentLoopManager(
            config=self.config,
            worker_group=self.actor_rollout_wg,
            rm_resource_pool=rm_resource_pool,
        )

        # Create AgentLoopManager for the teacher (SDPO-CoT) so the teacher's vLLM
        # HTTP server is properly initialized and generate_sequences works.
        if self.teacher_wg is not None and hasattr(self.config, "teacher"):
            from omegaconf import open_dict
            teacher_global_cfg = OmegaConf.create(
                OmegaConf.to_container(self.config, resolve=True, throw_on_missing=False)
            )
            teacher_n_gpus = OmegaConf.select(self.config, "teacher.n_gpus_per_node",
                                               default=self.config.trainer.n_gpus_per_node)
            with open_dict(teacher_global_cfg):
                teacher_global_cfg.actor_rollout_ref = teacher_global_cfg.teacher
                teacher_global_cfg.trainer.n_gpus_per_node = teacher_n_gpus
                teacher_global_cfg.reward_model.enable = False
            self.teacher_async_rollout_manager = AgentLoopManager(
                config=teacher_global_cfg,
                worker_group=self.teacher_wg,
            )

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        if (
            hasattr(self.config.actor_rollout_ref.actor.checkpoint, "async_save")
            and self.config.actor_rollout_ref.actor.checkpoint.async_save
        ) or (
            "async_save" in self.config.actor_rollout_ref.actor.checkpoint
            and self.config.actor_rollout_ref.actor.checkpoint["async_save"]
        ):
            print("skip write latest_checkpointed_iteration.txt when async_save is True")
            return
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)
            if self.use_rm and not self.use_reward_loop:
                self.rm_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()
            if self.use_rm and not self.use_reward_loop:
                self.rm_wg.stop_profile()

    def _get_dp_size(self, worker_group, role: str) -> int:
        """Get data parallel size from worker group dispatch info.

        This method retrieves the data parallel size by querying the dispatch info
        for the specified role. The dispatch info is cached for subsequent calls.

        Args:
            worker_group: The worker group to query dispatch info from.
            role: The role name (e.g., "actor", "critic") to get DP size for.

        Returns:
            The data parallel size (number of DP ranks).
        """
        if role not in worker_group._dispatch_info:
            dp_rank_mapping = worker_group._query_dispatch_info(role)
            worker_group._dispatch_info[role] = dp_rank_mapping
        else:
            dp_rank_mapping = worker_group._dispatch_info[role]
        return max(dp_rank_mapping) + 1

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        """Reorder the data on single controller such that each dp rank gets similar total tokens.

        When use_prefix_grouper is enabled, uses group-level balancing to keep samples with
        the same uid together on the same rank for prefix sharing optimization.
        """
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1)  # (train_batch_size,)
        workload_lst = calculate_workload(global_seqlen_lst)
        # Get dp_size from dispatch info to correctly balance across data parallel ranks
        # Note: world_size may include tensor/pipeline parallel dimensions, but we only want DP
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")

        # Use group-level balancing for PrefixGrouper to keep same-uid samples together
        if getattr(self, "use_prefix_grouper", False) and "uid" in batch.non_tensor_batch:
            from verl.utils.seqlen_balancing import get_group_balanced_partitions

            uid_list = list(batch.non_tensor_batch["uid"])
            seqlen_list = global_seqlen_lst.tolist()

            # Count number of uid groups
            num_groups = len(set(uid_list))

            if num_groups % dp_size != 0:
                raise ValueError(
                    f"PrefixGrouper with balance_batch requires num_uid_groups ({num_groups}) "
                    f"% dp_size ({dp_size}) == 0. "
                    f"This ensures each rank gets equal number of groups. "
                    f"Current batch_size={batch_size}, adjust batch_size to be a multiple of "
                    f"dp_size * rollout.n."
                )

            global_partition_lst = get_group_balanced_partitions(
                seqlen_list=seqlen_list,
                uid_list=uid_list,
                k_partitions=dp_size,
            )

        elif keep_minibatch:
            # Decouple the DP balancing and mini-batching.
            minibatch_size = self.config.actor_rollout_ref.actor.get("ppo_mini_batch_size")
            minibatch_num = len(workload_lst) // minibatch_size
            global_partition_lst = [[] for _ in range(dp_size)]
            for i in range(minibatch_num):
                rearrange_minibatch_lst = get_seqlen_balanced_partitions(
                    workload_lst[i * minibatch_size : (i + 1) * minibatch_size],
                    k_partitions=dp_size,
                    equal_size=True,
                )
                for j, part in enumerate(rearrange_minibatch_lst):
                    global_partition_lst[j].extend([x + minibatch_size * i for x in part])
        else:
            global_partition_lst = get_seqlen_balanced_partitions(workload_lst, k_partitions=dp_size, equal_size=True)
        # Place smaller micro-batches at both ends to reduce the bubbles in pipeline parallel.
        # Skip reordering within partitions for PrefixGrouper to maintain uid grouping
        if not getattr(self, "use_prefix_grouper", False):
            for idx, partition in enumerate(global_partition_lst):
                partition.sort(key=lambda x: (workload_lst[x], x))
                ordered_partition = partition[::2] + partition[1::2][::-1]
                global_partition_lst[idx] = ordered_partition

        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst.tolist(), partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def _compute_values(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, compute_loss=False)
            output = self.critic_wg.infer_batch(batch_td)
            output = output.get()
            values = tu.get(output, "values")
            values = no_padding_2_padding(values, batch_td)
            values = tu.get_tensordict({"values": values.float()})
            values = DataProto.from_tensordict(values)
        else:
            values = self.critic_wg.compute_values(batch)
        return values

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            metadata = {"calculate_entropy": False, "compute_loss": False}
            if self.ref_in_actor:
                metadata["no_lora_adapter"] = True
            tu.assign_non_tensor(batch_td, **metadata)
            if self.ref_in_actor:
                output = self.actor_rollout_wg.compute_log_prob(batch_td)
            else:
                output = self.ref_policy_wg.compute_ref_log_prob(batch_td)
            # gather output
            log_probs = tu.get(output, "log_probs")
            # step 4. No padding to padding
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            ref_log_prob = tu.get_tensordict({"ref_log_prob": log_probs.float()})
            ref_log_prob = DataProto.from_tensordict(ref_log_prob)
        else:
            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)

        return ref_log_prob

    def _compute_old_log_prob(self, batch: DataProto):
        if self.use_legacy_worker_impl == "disable":
            # TODO: remove step 1, 2, 4 after we make the whole training tensordict and padding free
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, calculate_entropy=True, compute_loss=False)
            output = self.actor_rollout_wg.compute_log_prob(batch_td)
            # gather output
            entropy = tu.get(output, "entropy")
            log_probs = tu.get(output, "log_probs")
            old_log_prob_mfu = tu.get(output, "metrics")["mfu"]
            # step 4. No padding to padding
            entropy = no_padding_2_padding(entropy, batch_td)
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            old_log_prob = tu.get_tensordict({"old_log_probs": log_probs.float(), "entropys": entropy.float()})
            old_log_prob = DataProto.from_tensordict(old_log_prob)
        else:
            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
            old_log_prob_mfu = 0
        return old_log_prob, old_log_prob_mfu

    def _update_actor(self, batch: DataProto) -> DataProto:
        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        # TODO: Make "temperature" single source of truth from generation.
        batch.meta_info["temperature"] = rollout_config.temperature
        # update actor
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to no-padding
            batch_td = left_right_2_no_padding(batch_td)
            calculate_entropy = self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
            ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
            seed = self.config.actor_rollout_ref.actor.data_loader_seed
            shuffle = self.config.actor_rollout_ref.actor.shuffle
            tu.assign_non_tensor(
                batch_td,
                calculate_entropy=calculate_entropy,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
            )

            actor_output = self.actor_rollout_wg.update_actor(batch_td)
            actor_output = tu.get(actor_output, "metrics")
            actor_output = rename_dict(actor_output, "actor/")
            # modify key name
            actor_output["perf/mfu/actor"] = actor_output.pop("actor/mfu")
            actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})
        else:
            actor_output = self.actor_rollout_wg.update_actor(batch)
        return actor_output

    def _update_critic(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to no-padding
            batch_td = left_right_2_no_padding(batch_td)
            ppo_mini_batch_size = self.config.critic.ppo_mini_batch_size
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            ppo_epochs = self.config.critic.ppo_epochs
            seed = self.config.critic.data_loader_seed
            shuffle = self.config.critic.shuffle
            tu.assign_non_tensor(
                batch_td,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
            )

            output = self.critic_wg.train_mini_batch(batch_td)
            output = output.get()
            output = tu.get(output, "metrics")
            output = rename_dict(output, "critic/")
            # modify key name
            output["perf/mfu/critic"] = output.pop("critic/mfu")
            critic_output = DataProto.from_single_dict(data={}, meta_info={"metrics": output})
        else:
            critic_output = self.critic_wg.update_critic(batch)
        return critic_output

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
            group_name=self.config.trainer.get("group_name", None),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        current_epoch = self.global_steps // len(self.train_dataloader)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch_output)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        if self.reward_fn is None:
                            raise ValueError("A reward_fn is required for REMAX advantage estimation.")

                        with marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            if not self.async_rollout_mode:
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                            else:
                                gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                            batch = batch.union(gen_baseline_output)
                            # compute reward model score on batch
                            rm_scores = None
                            if self.use_rm and "rm_scores" not in batch.batch.keys():
                                if not self.use_reward_loop:
                                    rm_scores = self.rm_wg.compute_rm_score(batch)
                                else:
                                    assert self.reward_loop_manager is not None, "RewardLoopManager is None"
                                    rm_scores = self.reward_loop_manager.compute_rm_score(batch)
                                batch = batch.union(rm_scores)

                            # Compute or extract reward for REMAX baseline
                            reward_baseline_tensor = self._compute_or_extract_reward(
                                batch, reward_fn=self.reward_fn, sum_reward=True
                            )

                            keys_to_pop = set(gen_baseline_output.batch.keys())
                            if rm_scores is not None:
                                keys_to_pop.update(rm_scores.batch.keys())
                            batch.pop(batch_keys=list(keys_to_pop))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del rm_scores, gen_baseline_batch, gen_baseline_output
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    # get images_seqlens
                    images_seqlens_all = []
                    for multi_modal_input in batch.non_tensor_batch["multi_modal_inputs"]:
                        if "image_grid_thw" not in multi_modal_input.keys():
                            continue
                        images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
                    batch.meta_info["images_seqlens"] = images_seqlens_all
                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            if not self.use_reward_loop:
                                reward_tensor = self.rm_wg.compute_rm_score(batch)
                            else:
                                assert self.reward_loop_manager is not None, "RewardLoopManager is None"
                                reward_tensor = self.reward_loop_manager.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        # Compute or extract reward for training
                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(
                                data=batch, config=self.config, tokenizer=self.tokenizer
                            )
                        else:
                            reward_tensor, reward_extra_infos_dict = self._compute_or_extract_reward(
                                batch, reward_fn=self.reward_fn, return_dict=False
                            )

                    # Operating Mode Selection:
                    # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                    # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                    #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

                        apply_bypass_mode(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:  # Recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            actor_config = self.config.actor_rollout_ref.actor
                            entropy_agg = agg_loss(
                                loss_mat=entropys,
                                loss_mask=response_masks,
                                loss_agg_mode=actor_config.loss_agg_mode,
                                loss_scale_factor=actor_config.loss_scale_factor,
                            )
                            old_log_prob_metrics = {
                                "actor/entropy": entropy_agg.detach().item(),
                                "perf/mfu/actor_infer": old_log_prob_mfu,
                            }
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                metrics.update(calculate_debug_metrics(batch))

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        _sdpo_cot_expand_k = 1  # used below when writing reward_extra_infos_dict
                        _zero_student_grpo = False  # set to True in sdpo_cot repair mode when grpo_student=False
                        _loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
                        if _loss_mode == "sdpo_cot" and self.teacher_wg is not None:
                            # SDPO-CoT: teacher actively generates k CoTs for every student response
                            with marked_timer("teacher_cot", timing_raw, color="magenta"):
                                cot_data, cot_metrics = self._generate_teacher_cot(batch, reward_tensor, reward_extra_infos_dict)
                                metrics.update(cot_metrics)
                                self._save_rollout_samples(batch, reward_tensor, cot_data)
                                distill_batch, distill_metrics, expand_k = self._build_cot_distill_batch(batch, cot_data)
                                _sdpo_cot_expand_k = expand_k  # save for reward_extra_infos_dict repeat below
                                if expand_k > 1:
                                    # use_all_k_cot=True: expand student batch to (bs*k,) to match distill batch
                                    batch = batch.repeat(repeat_times=expand_k, interleave=True)
                                batch = batch.union(distill_batch)
                                metrics.update(distill_metrics)

                            # Outer loop: update teacher every outer_loop_interval inner steps
                            from verl.utils.config import omega_conf_to_dataclass
                            from verl.workers.config.actor import CoTTeacherConfig
                            _cot_raw = OmegaConf.to_container(self.config.actor_rollout_ref.actor, resolve=True, throw_on_missing=False)
                            _cot_cfg = omega_conf_to_dataclass(_cot_raw.get("cot_teacher", {}), CoTTeacherConfig)
                            # If grpo_student=False, zero out student advantages after compute_advantage
                            if not _cot_cfg.grpo_student and _cot_cfg.use_repair_teacher:
                                _zero_student_grpo = True
                            else:
                                _zero_student_grpo = False
                            self.inner_loop_step_counter += 1
                            if self.inner_loop_step_counter % _cot_cfg.outer_loop_interval == 0:
                                current_avg_reward = reward_tensor.sum(-1).mean().item()
                                with marked_timer("teacher_outer_loop", timing_raw, color="cyan"):
                                    outer_metrics = self._outer_loop_teacher_update(
                                        cot_data, current_avg_reward, reward_tensor
                                    )
                                    metrics.update(outer_metrics)
                        else:
                            _zero_student_grpo = False
                            # Standard SDPO or vanilla: use historical rollout for self-distillation
                            self_distillation_data = self._maybe_build_self_distillation_batch(
                                batch, reward_tensor, reward_extra_infos_dict
                            )
                            if self_distillation_data is not None:
                                self_distillation_batch, self_distillation_metrics = self_distillation_data
                                batch = batch.union(self_distillation_batch)
                                metrics.update(self_distillation_metrics)

                        if reward_extra_infos_dict:
                            updated_extra = {}
                            for _k, _v in reward_extra_infos_dict.items():
                                _arr = np.array(_v)
                                if _sdpo_cot_expand_k > 1:
                                    # batch was repeated _sdpo_cot_expand_k times (interleave=True);
                                    # repeat extra info arrays to match the expanded batch size
                                    _arr = np.repeat(_arr, _sdpo_cot_expand_k, axis=0)
                                updated_extra[_k] = _arr
                            batch.non_tensor_batch.update(updated_extra)

                        # Save student rollout responses for inspection.
                        # sdpo_cot is excluded: _save_rollout_samples() above already handles it,
                        # and the batch may have been expanded to (bs*k,) by then.
                        if _loss_mode != "sdpo_cot":
                            self._save_student_rollout(batch, reward_tensor, reward_extra_infos_dict)

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute rollout correction: IS weights, rejection sampling, and metrics
                        # Only runs in decoupled mode (computes once per batch using stable π_old)
                        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                        if (
                            rollout_corr_config is not None
                            and "rollout_log_probs" in batch.batch
                            and not bypass_recomputing_logprobs  # Only in decoupled mode
                        ):
                            from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                            # Compute IS weights, apply rejection sampling, compute metrics
                            batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                            # IS and off-policy metrics already have rollout_corr/ prefix
                            metrics.update(is_metrics)

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                        if _zero_student_grpo:
                            batch.batch["advantages"] = torch.zeros_like(batch.batch["advantages"])

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                # Check if the conditions for saving a checkpoint are met.
                # The conditions include a mandatory condition (1) and
                # one of the following optional conditions (2/3/4):
                # 1. The save frequency is set to a positive value.
                # 2. It's the last training step.
                # 3. The current step number is a multiple of the save frequency.
                # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))

                # batch-level solve statistics using original reward_tensor (before any expansion)
                _sample_rewards = reward_tensor.sum(-1)  # (bs,) scalar reward per sample
                _rollout_n = self.config.actor_rollout_ref.rollout.n
                _num_prompts = _sample_rewards.shape[0] // _rollout_n
                _grouped = _sample_rewards[:_num_prompts * _rollout_n].view(_num_prompts, _rollout_n)
                metrics["batch/batch_solved"] = (_sample_rewards >= 0.5).float().mean().item()
                metrics["batch/batch_solved_none"] = int((_grouped.max(dim=1).values < 0.5).sum().item())
                metrics["batch/batch_solved_all"] = int((_grouped.min(dim=1).values >= 0.5).sum().item())

                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # compute variance proxy metrics
                gradient_norm = metrics.get("actor/grad_norm", None)
                metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
