import sys

def patch():
    with open('src/maxtext/input_pipeline/multihost_dataloading.py', 'r') as f:
        content = f.read()

    init_find = """  def __init__(self, get_ds_fn, preprocessing_fn, global_mesh, global_shape, sharding_spec=None, checkpoint_path="", elastic=False):"""
    init_replace = """  def __init__(self, get_ds_fn, preprocessing_fn, global_mesh, global_shape, sharding_spec=None, checkpoint_path="", elastic=False):
    self.get_ds_fn = get_ds_fn
    self.preprocessing_fn = preprocessing_fn
    self.global_shape = global_shape
    self.checkpoint_path = checkpoint_path
    self.elastic_flag = elastic
    self.remote_iterator_cls = colocated_python.colocated_python_class(RemoteIterator)"""
    
    content = content.replace(init_find, init_replace)

    # find where self.local_iterator is set inside __init__:
    old_local = """    remote_iterator_cls = colocated_python.colocated_python_class(RemoteIterator)
    self.local_iterator = remote_iterator_cls(
        get_ds_fn,  # pyrefly: ignore[bad-argument-count]
        preprocessing_fn,
        global_shape,
        checkpoint_path,
        elastic=elastic,  # pyrefly: ignore[unexpected-keyword]
    )"""
    new_local = """    self.local_iterator = self.remote_iterator_cls(
        self.get_ds_fn,
        self.preprocessing_fn,
        self.global_shape,
        self.checkpoint_path,
        elastic=self.elastic_flag,
    )"""
    content = content.replace(old_local, new_local)

    restore_find = """  def restore_state(self, step):
    replicated_cpu_sharding = NamedSharding(self.cpu_mesh, PartitionSpec())
    step_array = jnp.array(step, dtype=jnp.int32)
    step_array = jax.device_put(step_array, replicated_cpu_sharding)
    self.local_iterator.restore_state(step_array)  # pyrefly: ignore[missing-attribute]"""

    restore_replace = """  def restore_state(self, step):
    replicated_cpu_sharding = NamedSharding(self.cpu_mesh, PartitionSpec())
    step_array = jnp.array(step, dtype=jnp.int32)
    step_array = jax.device_put(step_array, replicated_cpu_sharding)
    # Re-create the iterator upon restore_state to bind to live endpoints for Elasticity
    self.local_iterator = self.remote_iterator_cls(
        self.get_ds_fn,
        self.preprocessing_fn,
        self.global_shape,
        self.checkpoint_path,
        elastic=self.elastic_flag,
    )
    self.local_iterator.restore_state(step_array)  # pyrefly: ignore[missing-attribute]"""

    content = content.replace(restore_find, restore_replace)

    with open('src/maxtext/input_pipeline/multihost_dataloading.py', 'w') as f:
        f.write(content)

patch()
