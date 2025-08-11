#!/usr/bin/env python3
import argparse
import os
import socket
import time
from typing import Tuple

import ray


def pick_free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


@ray.remote(num_gpus=1)
class NcclWorker:
    def __init__(self):
        self.rank = None
        self.world_size = None
        self.backend = None

    def get_node_ip(self) -> str:
        # Ray-safe way to get this actor's node IP
        import ray._private.services as rs
        return rs.get_node_ip_address()

    def pick_free_port_on_node(self) -> int:
        # Pick a free port on THIS actor's node to avoid driver/node mismatch
        with socket.socket() as sock:
            sock.bind(("", 0))
            return sock.getsockname()[1]

    def init_pg(self, master_addr: str, master_port: int, world_size: int, rank: int, backend: str = "nccl") -> str:
        import datetime
        import torch
        import torch.distributed as dist

        self.rank = rank
        self.world_size = world_size
        self.backend = backend

        # Ensure we are on this actor's first visible GPU
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

        dist.init_process_group(
            backend=backend,
            init_method=f"tcp://{master_addr}:{master_port}",
            world_size=world_size,
            rank=rank,
            timeout=datetime.timedelta(seconds=180),
        )
        return f"rank {rank} initialized on {master_addr}:{master_port}"

    def test_broadcast(self, value: int = 123) -> Tuple[int, int]:
        import torch
        import torch.distributed as dist

        t = torch.tensor([value if self.rank == 0 else 0], device="cuda" if torch.cuda.is_available() else "cpu")
        dist.broadcast(t, src=0)
        return int(t.item()), value

    def test_allreduce(self) -> Tuple[float, float]:
        import torch
        import torch.distributed as dist

        x = torch.tensor([float(self.rank)], device="cuda" if torch.cuda.is_available() else "cpu")
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        expected = sum(float(r) for r in range(self.world_size))
        return float(x.item()), float(expected)

    def finalize(self) -> str:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()
        return f"rank {self.rank} finalized"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--backend", type=str, default="nccl", choices=["nccl", "gloo"])  # gloo 可用于 CPU 冒烟
    parser.add_argument("--address", type=str, default=None, help="Ray cluster address, default local")
    args = parser.parse_args()

    # Optional NIC hint for NCCL/GLOO
    #os.environ.setdefault("NCCL_SOCKET_IFNAME", os.environ.get("NCCL_SOCKET_IFNAME", "^lo,docker"))
    os.environ.setdefault("NCCL_DEBUG", os.environ.get("NCCL_DEBUG", "INFO"))
    #os.environ.setdefault("GLOO_SOCKET_IFNAME", os.environ.get("GLOO_SOCKET_IFNAME", os.environ["NCCL_SOCKET_IFNAME"]))

    ray.init(address=args.address)

    # Validate resources and decide actor resource requirements dynamically
    cluster_gpus = int(ray.cluster_resources().get("GPU", 0))
    print(f"Ray cluster resources: {ray.cluster_resources()}")

    if args.backend == "nccl":
        if cluster_gpus < args.num_workers:
            raise RuntimeError(
                f"Requested {args.num_workers} NCCL workers but only {cluster_gpus} GPUs available. "
                f"Reduce --num-workers or connect to a cluster via --address."
            )
        workers = [NcclWorker.options(num_gpus=1).remote() for _ in range(args.num_workers)]
    else:  # gloo on CPU
        workers = [NcclWorker.options(num_gpus=0).remote() for _ in range(args.num_workers)]

    # Inspect worker placement
    ips = ray.get([w.get_node_ip.remote() for w in workers])
    unique_ips = sorted(set(ips))
    print(f"Worker node IPs: {ips}")
    print(f"Unique nodes: {unique_ips}")

    # Choose rank0 actor node IP作为 master_addr
    rank0_ip = ips[0]
    # Pick the rendezvous port ON rank0's node
    port = ray.get(workers[0].pick_free_port_on_node.remote())

    # If single-node, prefer loopback to avoid NIC/firewall oddities
    master_addr = "127.0.0.1" if len(unique_ips) == 1 else rank0_ip

    # Init PG: 并发初始化所有 rank，避免等待 rank0 完成导致死锁
    print(f"Initializing process group on {master_addr}:{port}, world_size={args.num_workers}, backend={args.backend}")
    init_refs = []
    # schedule rank0 first to bind store, but DO NOT await
    init_refs.append(workers[0].init_pg.remote(master_addr, port, args.num_workers, 0, args.backend))
    time.sleep(0.5)
    init_refs.extend(
        [workers[r].init_pg.remote(master_addr, port, args.num_workers, r, args.backend) for r in range(1, args.num_workers)]
    )
    print("Initialized:")
    for s in ray.get(init_refs):
        print(" -", s)

    # Test broadcast
    print("Testing broadcast...")
    brefs = [w.test_broadcast.remote(123) for w in workers]
    bvals = ray.get(brefs)
    print("Broadcast results (got, expected):", bvals)
    assert all(got == exp == 123 for got, exp in bvals), "broadcast mismatch"

    # Test allreduce
    print("Testing all_reduce SUM...")
    arefs = [w.test_allreduce.remote() for w in workers]
    avals = ray.get(arefs)
    print("AllReduce results (got, expected):", avals)
    assert all(abs(got - exp) < 1e-4 for got, exp in avals), "all_reduce mismatch"

    # Finalize
    frefs = [w.finalize.remote() for w in workers]
    print("Finalize:")
    for s in ray.get(frefs):
        print(" -", s)

    print("NCCL + Ray sanity check passed.")


if __name__ == "__main__":
    main() 