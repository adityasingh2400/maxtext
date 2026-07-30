# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Simplified Multi-Slice Weight Transfer for MaxText using TPU-Raiden without ACK Server."""

from __future__ import annotations

import argparse
import os
import socket
import time
from typing import Any, List, Tuple, Dict

# Default host platform devices if XLA_FLAGS is not set
if "XLA_FLAGS" not in os.environ:
  os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

try:
  import google.protobuf.runtime_version

  google.protobuf.runtime_version.ValidateProtobufRuntimeVersion = lambda *args, **kwargs: None
except (ImportError, AttributeError):
  pass

try:
  from tpu_raiden.api.jax import weight_synchronizer
  from tpu_raiden.frameworks.jax import resharding_planner
  from tpu_raiden.rpc import raiden_service_pb2

  if weight_synchronizer._weight_synchronizer is None:  # pylint: disable=protected-access
    raise RuntimeError("tpu-raiden native C++ extension is not available!")
except Exception as e:  # pylint: disable=broad-exception-caught
  raise RuntimeError(
      f"tpu-raiden is required for transfer_weights_raiden_simple.py but could not be imported: {e}"
  ) from e


def str2bool(v: Any) -> bool:
  """Parses boolean values from string CLI arguments."""
  if isinstance(v, bool):
    return v
  if v.lower() in ("yes", "true", "t", "y", "1"):
    return True
  if v.lower() in ("no", "false", "f", "n", "0"):
    return False
  raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_args(raw_args: list[str] | None = None) -> argparse.Namespace:
  """Parses command line arguments."""
  parser = argparse.ArgumentParser(description="Simplified tpu-raiden weight transfer without ACK server.")
  parser.add_argument(
      "--weight_size_mb",
      type=int,
      default=8192,
      help="Total payload size in MB for model weights (default: 8192 MB / 8 GB).",
  )
  parser.add_argument(
      "--num_layers",
      type=int,
      default=12,
      help="Number of synthetic Transformer layers.",
  )
  parser.add_argument(
      "--iterations",
      type=int,
      default=5,
      help="Number of benchmark iterations.",
  )
  parser.add_argument(
      "--warmup_iterations",
      type=int,
      default=3,
      help="Number of warmup iterations.",
  )
  parser.add_argument(
      "--source_ip",
      type=str,
      default="0.0.0.0",
      help="Source host IP address (Sender).",
  )
  parser.add_argument(
      "--dest_ip",
      type=str,
      default="127.0.0.1",
      help="Destination host IP address (Receiver).",
  )
  parser.add_argument(
      "--dest_port",
      type=int,
      default=29500,
      help="Destination Raiden service port.",
  )
  parser.add_argument(
      "--verify_correctness",
      type=str2bool,
      default=True,
      help="Verify values after transfer.",
  )
  return parser.parse_args(raw_args)


def setup_multi_slice_devices() -> Tuple[List[Any], List[Any]]:
  """Sets up source and destination device lists across 2 TPU slices/processes."""
  if jax.process_count() > 1:
    devices = jax.local_devices()
    src_devices = devices
    dst_devices = devices
  else:
    devices = jax.devices()
    num_devices = len(devices)
    half = max(1, num_devices // 2)
    src_devices = devices[:half]
    dst_devices = devices[half:]
  return src_devices, dst_devices


def calculate_layer_dimensions(target_total_bytes: int, num_layers: int) -> Tuple[int, int]:
  """Calculates layer 2D matrix shape to match target byte size."""
  bytes_per_layer = target_total_bytes / num_layers
  elements_per_layer = bytes_per_layer / 4
  hidden_dim = 4096
  raw_intermediate_dim = int(elements_per_layer / hidden_dim)
  intermediate_dim = ((raw_intermediate_dim + 15) // 16) * 16
  return hidden_dim, max(16, intermediate_dim)


def create_synthetic_weights(num_layers: int, total_size_mb: int, mesh: Mesh, sharding_spec: P) -> List[jax.Array]:
  """Generates synthetic 2D weight arrays with given sharding spec."""
  total_bytes = total_size_mb * 1024 * 1024
  dim0, dim1 = calculate_layer_dimensions(total_bytes, num_layers)

  sharding = NamedSharding(mesh, sharding_spec)
  arrays = []

  for i in range(num_layers):
    raw_array = jnp.ones((dim0, dim1), dtype=jnp.float32) * (i + 1.0)
    sharded_array = jax.device_put(raw_array, sharding)
    arrays.append(sharded_array)
  return arrays


def get_dst_sharding_for_array(arr: jax.Array, dst_mesh: Mesh, dst_sharding_spec: P) -> NamedSharding:
  """Creates destination sharding for an array."""
  return NamedSharding(dst_mesh, dst_sharding_spec)


def build_resharding_start_request(
    flat_src: List[Any],
    src_sharding: NamedSharding,
    dst_sharding: NamedSharding,
    dest_ip: str,
    dest_port: int,
) -> raiden_service_pb2.StartTransferRequest:
  """Builds a StartTransferRequest protobuf containing reshard_push_schedules."""
  start_req = raiden_service_pb2.StartTransferRequest(is_sender=True)
  has_reshard = False

  for idx, arr in enumerate(flat_src):
    if arr.ndim == 2:
      global_shape = arr.shape
      try:
        chunks = resharding_planner.make_resharding_plan(global_shape, src_sharding, dst_sharding)
      except Exception:  # pylint: disable=broad-exception-caught
        continue

      if not chunks:
        continue

      has_reshard = True
      unit = start_req.src_units.add()
      unit.data_name = str(idx)

      src_devices = src_sharding.mesh.devices.flatten()
      dst_devices = dst_sharding.mesh.devices.flatten()

      src_map = src_sharding.devices_indices_map(global_shape)
      dst_map = dst_sharding.devices_indices_map(global_shape)

      itemsize = arr.dtype.itemsize

      for chunk in chunks:
        src_dev = src_devices[chunk.src_device_id]
        dst_dev = dst_devices[chunk.dst_device_id]

        _, src_col_slice = src_map[src_dev]
        _, dst_col_slice = dst_map[dst_dev]

        has_src_cols = src_col_slice.stop is not None and src_col_slice.start is not None
        src_cols = (src_col_slice.stop - src_col_slice.start) if has_src_cols else global_shape[1]

        has_dst_cols = dst_col_slice.stop is not None and dst_col_slice.start is not None
        dst_cols = (dst_col_slice.stop - dst_col_slice.start) if has_dst_cols else global_shape[1]

        r_start, _, c_start, _ = chunk.src_slice
        d_r_start, _, d_c_start, _ = chunk.dst_slice
        c_rows, c_cols = chunk.shape

        schedule = start_req.shard_push_schedules[chunk.src_device_id]
        entry = schedule.entries.add()
        entry.dst_peer = f"{dest_ip}:{dest_port}"
        entry.dst_shard_idx = chunk.dst_device_id
        entry.src_block_id = idx
        entry.dst_block_id = idx
        if hasattr(entry, "layer_idx"):
          entry.layer_idx = idx
        entry.src_offset_bytes = (r_start * src_cols + c_start) * itemsize
        entry.dst_offset_bytes = (d_r_start * dst_cols + d_c_start) * itemsize
        entry.size_bytes = c_cols * itemsize
        if hasattr(entry, "src_stride_bytes"):
          entry.src_stride_bytes = src_cols * itemsize
          entry.dst_stride_bytes = dst_cols * itemsize
          entry.count = c_rows

  return start_req if has_reshard else raiden_service_pb2.StartTransferRequest(is_sender=True)


def trigger_raiden_transfer(
    ws_source: weight_synchronizer.WeightSynchronizer,
    dest_ip: str,
    start_transfer_req: raiden_service_pb2.StartTransferRequest | None = None,
    dest_port: int = 29500,
):
  """Triggers Raiden weight transfer over network via native C++ listener without custom ACK sockets."""
  req = raiden_service_pb2.ControlRequest(
      command=raiden_service_pb2.ControlRequest.COMMAND_START_TRANSFER,
      peers=[f"{dest_ip}:{dest_port}"],
      start_transfer_request=start_transfer_req,
  )
  payload = req.SerializeToString()
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.connect(("127.0.0.1", ws_source.listener_port))
    sock.sendall(len(payload).to_bytes(4, "big") + payload)
    resp_len = int.from_bytes(sock.recv(4), "big")
    resp_bytes = sock.recv(resp_len)
    resp = raiden_service_pb2.ControlResponse()
    resp.ParseFromString(resp_bytes)
    if not resp.success:
      raise RuntimeError(f"Raiden transfer failed: {resp.message}")


def transfer_and_benchmark(
    args: argparse.Namespace,
    src_devices: List[Any],
    dst_devices: List[Any],
    src_sharding_spec: P,
    dst_sharding_spec: P,
    scenario_name: str,
    source_ip: str,
    dest_ip: str,
    dest_port: int,
    is_sender: bool,
    is_receiver: bool,
) -> Dict[str, Any]:
  """Performs weight synchronization and benchmarks latency/throughput without ACK server."""
  src_mesh = Mesh(np.array(src_devices), axis_names=("devices",))
  dst_mesh = Mesh(np.array(dst_devices), axis_names=("devices",))

  total_bytes = args.weight_size_mb * 1024 * 1024
  dim0, dim1 = calculate_layer_dimensions(total_bytes, args.num_layers)
  actual_bytes_per_layer = dim0 * dim1 * 4
  total_payload_bytes = actual_bytes_per_layer * args.num_layers
  total_payload_mb = total_payload_bytes / (1024 * 1024)

  print(f"\n--- Running Simplified Benchmark: {scenario_name} ---", flush=True)
  print(f"Total payload size: {total_payload_mb:.2f} MB ({total_payload_bytes} bytes)", flush=True)

  flat_src = create_synthetic_weights(args.num_layers, args.weight_size_mb, src_mesh, src_sharding_spec)
  dst_shardings = [get_dst_sharding_for_array(arr, dst_mesh, dst_sharding_spec) for arr in flat_src]

  if is_receiver:
    flat_dst_init = [
        jax.device_put(jnp.zeros((dim0, dim1), dtype=jnp.float32), dst_sharding) for dst_sharding in dst_shardings
    ]

  listener_port = dest_port + 300 if is_sender else dest_port + 400

  syncer_src = None
  syncer_dst = None

  if is_sender:
    syncer_src = weight_synchronizer.WeightSynchronizer(flat_src, bind_ip=source_ip, listener_port=listener_port)

  if is_receiver:
    syncer_dst = weight_synchronizer.WeightSynchronizer(flat_dst_init, local_port=dest_port)

  src_sharding = NamedSharding(src_mesh, src_sharding_spec)
  dst_sharding = NamedSharding(dst_mesh, dst_sharding_spec)
  start_req = build_resharding_start_request(flat_src, src_sharding, dst_sharding, dest_ip, dest_port)

  # 1. Warmup Iterations
  for w in range(args.warmup_iterations):
    print(f"  Warmup iteration {w + 1}/{args.warmup_iterations}...", flush=True)
    if is_sender:
      syncer_src.d2h()
      trigger_raiden_transfer(syncer_src, dest_ip, start_transfer_req=start_req, dest_port=dest_port)
      time.sleep(2.0)

    if is_receiver:
      time.sleep(2.0)
      syncer_dst.h2d()

  latencies = []

  # 2. Benchmark Iterations
  for it in range(args.iterations):
    t_start = time.perf_counter()
    if is_sender:
      syncer_src.d2h()
      trigger_raiden_transfer(syncer_src, dest_ip, start_transfer_req=start_req, dest_port=dest_port)
      time.sleep(2.0)

    if is_receiver:
      time.sleep(2.0)
      syncer_dst.h2d()

    t_end = time.perf_counter()
    elapsed_ms = (t_end - t_start) * 1000.0
    latencies.append(elapsed_ms)
    print(f"  Iteration {it + 1}/{args.iterations}: {elapsed_ms:.2f} ms", flush=True)

  # 3. Correctness Verification
  if is_receiver and args.verify_correctness:
    print("Verifying transferred weight correctness on receiver...", flush=True)
    syncer_dst.h2d()
    for idx, (expected_arr, dst_arr) in enumerate(zip(flat_src, flat_dst_init)):
      expected_data = np.asarray(expected_arr)
      actual_data = np.asarray(dst_arr)
      if not np.allclose(expected_data, actual_data, rtol=1e-5, atol=1e-5):
        raise ValueError(f"Correctness check failed on layer {idx}!")
    print("VERIFICATION PASSED: All weights matched expected values!", flush=True)

  avg_latency_ms = float(np.mean(latencies))
  min_latency_ms = float(np.min(latencies))
  throughput_gbps = (total_payload_bytes / (1024**3)) / (avg_latency_ms / 1000.0)

  print(f"Results for {scenario_name}:", flush=True)
  print(f"  Avg Latency: {avg_latency_ms:.3f} ms", flush=True)
  print(f"  Min Latency: {min_latency_ms:.3f} ms", flush=True)
  print(f"  Throughput : {throughput_gbps:.3f} GB/s", flush=True)

  return {
      "scenario": scenario_name,
      "payload_bytes": total_payload_bytes,
      "payload_mb": total_payload_mb,
      "avg_latency_ms": avg_latency_ms,
      "min_latency_ms": min_latency_ms,
      "throughput_gbps": throughput_gbps,
  }


def main(raw_args: list[str] | None = None):
  """Main entry point for multi-slice weight transfer benchmark without ACK server."""
  args = parse_args(raw_args)

  print("=========================================================", flush=True)
  print("MaxText TPU Raiden Multi-Slice Simplified Weight Transfer", flush=True)
  print("=========================================================", flush=True)
  print(f"Layers: {args.num_layers}, Weight Size Target: {args.weight_size_mb} MB", flush=True)
  print(f"Iterations: {args.iterations}, Warmup Iterations: {args.warmup_iterations}", flush=True)

  src_devices, dst_devices = setup_multi_slice_devices()

  source_ip = args.source_ip
  dest_ip = args.dest_ip
  dest_port = args.dest_port

  is_sender = False
  is_receiver = False

  if jax.process_count() > 1:
    local_host_ips = socket.gethostbyname_ex(socket.gethostname())[2]
    local_host_ips.append(socket.gethostname())
    local_host_ips.append("127.0.0.1")

    if source_ip in local_host_ips or source_ip == "0.0.0.0":
      is_sender = True
    if dest_ip in local_host_ips:
      is_receiver = True

    if not is_sender and not is_receiver:
      if jax.process_index() == 0:
        is_sender = True
      else:
        is_receiver = True
  else:
    is_sender = True
    is_receiver = True

  print(
      f"  [Role Check] Hostname: {socket.gethostname()}, Local IP: {socket.gethostbyname(socket.gethostname())},"
      f" Source IP: {source_ip}, Dest IP: {dest_ip}",
      flush=True,
  )
  print(f"  [Role Result] is_sender={is_sender}, is_receiver={is_receiver}", flush=True)

  results = []
  scenarios = [
      ("4-way FSDP (Host 0) -> 4-way TP (Host 1)", P("devices", None), P(None, "devices")),
  ]

  for scenario_name, src_sharding_spec, dst_sharding_spec in scenarios:
    res = transfer_and_benchmark(
        args,
        src_devices,
        dst_devices,
        src_sharding_spec,
        dst_sharding_spec,
        scenario_name,
        source_ip,
        dest_ip,
        dest_port,
        is_sender,
        is_receiver,
    )
    results.append(res)

  print("\n=========================================================", flush=True)
  print("BENCHMARK SUMMARY RESULT", flush=True)
  print("=========================================================", flush=True)
  print(f"{'Transfer Scenario':<40} | {'Payload (GB)':<12} | {'Latency (ms)':<12} | {'Throughput (GB/s)':<15}")
  print("-" * 87)
  for r in results:
    payload_gb = r["payload_bytes"] / (1024**3)
    print(f"{r['scenario']:<40} | {payload_gb:<12.2f} | {r['avg_latency_ms']:<12.3f} | {r['throughput_gbps']:<15.3f}")
  print("=========================================================", flush=True)


if __name__ == "__main__":
  main()
