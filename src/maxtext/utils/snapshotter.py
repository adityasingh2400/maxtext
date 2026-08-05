"""Alias for Orbax Snapshotter with MaxText resiliency fixes."""

import logging
import threading
import time
import sys
import jax
import jax.numpy as jnp
import numpy as np

from etils import epath
from orbax.checkpoint.experimental.v1 import training
from orbax.checkpoint.experimental.v1._src.tree import types as tree_types
from orbax.checkpoint.experimental.v1._src.training.pathways.snapshotter import Snapshotter as BaseSnapshotter
from orbax.checkpoint.experimental.v1._src.training.pathways.snapshotter import is_shardable_array

from pathwaysutils.experimental import concatenate_by_mesh_axis
from pathwaysutils.experimental import split_by_mesh_axis



class Snapshotter(BaseSnapshotter):
  def save(self, step: int, state: tree_types.PyTree) -> None:
    if self._queue.full():
      logging.warning("Snapshotter busy. Skipping snapshot for step %d", step)
      return
    super().save(step, state)

  def join(self) -> None:
    self._queue.join()
