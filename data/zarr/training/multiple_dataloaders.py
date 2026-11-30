import random
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset


class ScheduledMultiLoader(IterableDataset):
    """
    Holds several DataLoaders and yields exactly one batch per step from one of them.
    - mode="alternate": fixed round-robin (0, 1, 0, 1, ...)
    - mode="weighted": pick a loader at random with the given probs (e.g. [0.3, 0.7])
    """

    def __init__(
        self,
        loaders: List[DataLoader],
        steps_per_epoch: int,
        mode: str = "alternate",  # "alternate" or "weighted"
        probs: Optional[Sequence[float]] = None,  # only used when mode="weighted"
        seed: Optional[int] = None,
    ):
        assert len(loaders) >= 2, "at least two DataLoaders are required"
        self.loaders = loaders
        self.steps_per_epoch = steps_per_epoch
        self.mode = mode
        self.probs = probs
        self.seed = seed

        if mode == "weighted":
            assert probs is not None and len(probs) == len(loaders), (
                "len(probs) must equal len(loaders)"
            )
            self.probs = np.asarray(probs)
            self.probs = self.probs / self.probs.sum()

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        if self.seed is not None:
            random.seed(self.seed)

        iters = [iter(l) for l in self.loaders]

        def _next_from(i: int):
            try:
                return next(iters[i])
            except StopIteration:
                # this loader is exhausted: restart it with a fresh iterator
                iters[i] = iter(self.loaders[i])
                return next(iters[i])

        # round-robin index
        alt_idx = 0

        for step in range(self.steps_per_epoch):
            if self.mode == "alternate":
                i = alt_idx % len(self.loaders)
                alt_idx += 1
            elif self.mode == "weighted":
                i = np.random.choice(len(self.loaders), p=self.probs)
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

            batch = _next_from(i)
            yield batch
