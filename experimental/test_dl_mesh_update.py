import sys
import os

import pathwaysutils
import jax
import jax.experimental.colocated_python


import jax.numpy as jnp
from jax.sharding import Mesh
import maxtext.common.goodput as goodput
from maxtext.input_pipeline.multihost_dataloading import RemoteIteratorWrapper
from maxtext.common.data_loader import DataLoader
from maxtext.configs import pyconfig

class MockConfig:
    def __init__(self):
        self.global_batch_size_to_load = 4
        self.max_target_length = 4
        self.max_checkify = False
        self.enable_diloco = False
        self.dcn_data_parallelism = 1
        self.ici_data_parallelism = 4
        self.dataset_type = "mock"
        self.reuse_example_batch = False
        self.elastic_enabled = False
        
        # New mesh topologies
        self.ici_fsdp_parallelism = 1
        self.ici_tensor_parallelism = 1
        self.ici_sequence_parallelism = 1
        self.ici_autoregressive_parallelism = 1
        self.dcn_fsdp_parallelism = 1
        self.dcn_tensor_parallelism = 1
        self.dcn_sequence_parallelism = 1
        self.dcn_autoregressive_parallelism = 1
        self.logical_axis_rules = (('batch', ('dcn', 'ici')),)
        self.input_data_sharding_logical_axes = ['batch']
def get_ds_fn(dataloading_host_index, dataloading_host_count):
    import numpy as np
    def gen():
        i = 0
        from maxtext import max_logging
        import sys
        # Need to dynamically fetch the config from the main module because we are mocking
        # multiple hosts in a single process.
        main_module = sys.modules['__main__']
        while True:
            # We fetch exactly what the global batch is currently set to in the mock test
            batch_size = main_module.config.global_batch_size_to_load
            yield {"inputs": np.ones((batch_size, 4), dtype=np.float32) * i}
            i += 1
    return gen()

def preprocessing_fn(dataset):
    return dataset

class MockRecorder:
    def record_time(self, *args, **kwargs):
        class Ctx:
            def __enter__(self): pass
            def __exit__(self, *args): pass
        return Ctx()

config = MockConfig()
def main(argv):
    pathwaysutils.initialize()

    devices = jax.devices()
    print(f"Total devices: {len(devices)}")
    if len(devices) < 4:
        print("Need at least 4 devices for this test. Exiting.")
        return

    global config
    goodput.maybe_record_goodput = lambda a, b: MockRecorder().record_time()
    
    mesh_2_slice = Mesh(devices[:4], ("data",))
    mesh_1_slice_1 = Mesh(devices[:2], ("data",))
    mesh_1_slice_2 = Mesh(devices[2:4], ("data",))

    print("1. Creating RemoteIterator on 2 slices")
    config.global_batch_size_to_load = 4
    wrapper = RemoteIteratorWrapper(get_ds_fn, preprocessing_fn, mesh_2_slice, (4, 4))
    loader = DataLoader(config, mesh_2_slice, wrapper, MockRecorder())
    batch = loader.load_next_batch()
    print(f"Batch from 2 slices: {batch['inputs'].shape}")

    print("2. Changing mesh to 1 of the slices (slice 1)")
    config.global_batch_size_to_load = 2
    loader.update_mesh(config, mesh_1_slice_1)
    batch = loader.load_next_batch()
    print(f"Batch from 1 slice (slice 1): {batch['inputs'].shape}")

    print("3. Changing mesh back to 2 slices and iterator")
    config.global_batch_size_to_load = 4
    loader.update_mesh(config, mesh_2_slice)
    batch = loader.load_next_batch()
    print(f"Batch from 2 slices (back to 2): {batch['inputs'].shape}")

    print("4. Switch slices and single slice iterator (slice 2)")
    config.global_batch_size_to_load = 2
    loader.update_mesh(config, mesh_1_slice_2)
    batch = loader.load_next_batch()
    print(f"Batch from 1 slice (slice 2): {batch['inputs'].shape}")

    print("5. Back to both slices in a new mesh with a new iterator")
    config.global_batch_size_to_load = 4
    loader.update_mesh(config, mesh_2_slice)
    batch = loader.load_next_batch()
    print(f"Batch from 2 slices (final): {batch['inputs'].shape}")

if __name__ == "__main__":
    from absl import app
    app.run(main)
