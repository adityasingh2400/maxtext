import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
import numpy as np
from jax.experimental import colocated_python

@colocated_python.colocated_python_class
class RemoteClass:
    def __init__(self):
        self.state = 0
    
    def process_array(self, arr):
        print(f"Inside sidecar! Got: {arr}")
        if isinstance(arr, int):
            self.state = arr
        else:
            self.state = arr.addressable_data(0).item()
        return None

def run_repro():
    print("Creating RemoteClass...")
    remote = RemoteClass()
    
    devices = np.array(jax.devices())
    mesh = Mesh(devices.reshape((len(devices), 1)), ('data', 'model'))
    
    sharding = NamedSharding(mesh, PartitionSpec())
    
    print("Placing array on device...")
    step = 5
    step_array = jnp.array(step, dtype=jnp.int32)
    sharded_array = jax.device_put(step_array, sharding)
    
    print("Testing isolated RPC call with int...")
    remote.process_array(5)
    print("Success with int!")
    
    print("Testing isolated RPC call with sharded_array...")
    remote.process_array(sharded_array)
    print("Success with sharded_array!")

if __name__ == "__main__":
    import pathwaysutils
    pathwaysutils.initialize()
    run_repro()
