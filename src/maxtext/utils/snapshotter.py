"""Alias for Orbax Snapshotter with MaxText resiliency fixes."""

from orbax.checkpoint.experimental.v1._src.training.pathways.snapshotter import Snapshotter as BaseSnapshotter

class Snapshotter(BaseSnapshotter):
  pass
