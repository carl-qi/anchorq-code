import abc
import copy
import json
import os

import torch
import numpy as np


from anchorq.algorithms.configuration_algorithm import BaseAlgorithmConfig
from anchorq.utils.network_utils import CriticEnsemble


def get_value(x):
    if isinstance(x, torch.Tensor) or isinstance(x, np.ndarray):
        return x.item()
    else:
        return x


class BaseAlgorithm(abc.ABC):
    """
    A base algorithm for all algorithms used to train policies.
    """

    def __init__(self, config: BaseAlgorithmConfig):
        self.config = config
        self.component_names = []
        self.step_counter = 0
        self.logger = config.logger
        # Shared step counters. The runner installs this via ``set_step_tracker``
        # and subclasses bump ``gradient_step`` on it from within ``train_step``.
        self.step_tracker = None

    def set_step_tracker(self, tracker) -> None:
        self.step_tracker = tracker

    @abc.abstractmethod
    def train_step(self, batch: torch.Tensor, logging_prefix: str = None, rollout_step: int = None):
        """
        A single training step for the algorithm.
        """
        pass

    def _create_critic_ensemble(self, base_critic, num_critics):
        """Create an ensemble of critics from a single base critic."""
        critics = []

        def reset_parameters(module):
            for child in module.children():
                reset_parameters(child)

            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

        for i in range(num_critics):
            # Create a copy that shares the heavy feature extractor, but has its own output head
            critic_copy = copy.deepcopy(base_critic)
            # Reset parameters for diversity
            reset_parameters(critic_copy)
            if self.pooled_critic_features:
                # share mlp parts
                if hasattr(base_critic, "obs_featurizer"):
                    critic_copy.obs_featurizer = base_critic.obs_featurizer
                    critic_copy.output_mlp = base_critic.output_mlp
            critics.append(critic_copy)
        return CriticEnsemble(critics)

    def save(self, save_dir: str):
        # go through all the components and save them
        for component in self.component_names:
            if hasattr(self, component):
                component_obj = getattr(self, component)
                file_path = os.path.join(save_dir, f"{component}.pt")
                torch.save(component_obj, file_path)

        # Save the training state (like the step or log_ent_coef)
        with open(os.path.join(save_dir, "training_state.json"), "w") as f:
            training_state = {
                "step": self.step_counter,
                "log_ent_coef": get_value(self.log_ent_coef) if hasattr(self, "log_ent_coef") else None,
            }
            json.dump(training_state, f)

    def load(self, load_dir: str):
        # go through all the components and load them
        for component in self.component_names:
            if hasattr(self, component):
                file_path = os.path.join(load_dir, f"{component}.pt")
                # Missing components are silently skipped, so a checkpoint
                # saved without some component still loads; that component
                # keeps its freshly initialized value.
                if not os.path.exists(file_path):
                    continue
                # Load the component
                loaded_component = torch.load(file_path, map_location="cpu", weights_only=False)

                # Move to the same device as the current component if it's a model
                if hasattr(loaded_component, "parameters"):
                    current_component = getattr(self, component)
                    if hasattr(current_component, "parameters"):
                        # Get device of current component
                        try:
                            device = next(current_component.parameters()).device
                            loaded_component = loaded_component.to(device)
                        except StopIteration:
                            # No parameters, leave as is
                            pass

                setattr(self, component, loaded_component)

        with open(os.path.join(load_dir, "training_state.json"), "r") as f:
            training_state = json.load(f)
            self.step_counter = training_state["step"]
            if training_state["log_ent_coef"] is not None and hasattr(self, "log_ent_coef"):
                self.log_ent_coef.data = torch.tensor(training_state["log_ent_coef"])
