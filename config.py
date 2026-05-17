from dataclasses import dataclass, field
from typing import List

@dataclass
class Config:
    # move simulations up for stronger MCTS
    simulation_times: int = 800
    capacity: int = 200_000
    gamma: float = 1.0

    # how many initial steps to keep stochastic sampling
    sampling_steps: int = 30
    # training minibatch size (may be large, tuned to available RAM/CPU)
    batch_size: int = 1024
    warmup_size: int = 1000

    lr_schedule: List[dict] = field(default_factory=lambda: [
        {"train": 0, "lr": 0.02},
        {"train": 300_000, "lr": 0.002},
        {"train": 500_000, "lr": 0.0002},
    ])

    root_dirichlet_alpha: float = 0.3
    root_exploration_fraction: float = 0.25

    # PUCT hyperparams
    c_base: float = 19652.0
    c_init: float = 1.25


cfg = Config()
