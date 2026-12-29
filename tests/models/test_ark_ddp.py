"""Two-rank Ark training test. Requires the README training dependencies and FLAME_DIR."""

import os
import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh


def _check_ark_ddp(rank, rendezvous, policy, backend):
    if os.environ.get("FLAME_DIR"):
        sys.path.insert(0, os.environ["FLAME_DIR"])
    from train import parallelize, use_accumulating_ddp
    from fla.models.ark.configuration_ark import ArkConfig

    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        # Isolate the training wrapper from attention and optimizer rounding.
        model = torch.nn.Linear(2, 1, bias=False, device=device)
        model.config = ArkConfig()
        dims = SimpleNamespace(dp_replicate_enabled=True, dp_shard_enabled=False,
                               tp_enabled=False, cp_enabled=False, pp_enabled=False)
        config = SimpleNamespace(activation_checkpoint=SimpleNamespace(mode="none"),
                                 training=SimpleNamespace(compile=False, gradient_accumulation_steps=2))
        assert use_accumulating_ddp(dims, config)
        parallelize(model, init_device_mesh(device.type, (2,), mesh_dim_names=("dp_replicate",)), dims, config)

        # Different rank-local gradients make both early sync and missing sync observable.
        # All products and sums are exactly representable even after BF16 rounding.
        x = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=torch.bfloat16, device=device)
        dy = torch.tensor([[1, 2], [3, -1]], dtype=torch.bfloat16, device=device)
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            for micro in range(config.training.gradient_accumulation_steps):
                last = micro + 1 == config.training.gradient_accumulation_steps
                model.set_requires_gradient_sync(last)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    output = model(x[rank, micro])
                output.backward(dy[rank, micro:micro + 1])
                assert output.dtype == dy.dtype == torch.bfloat16
                products = x.float() * dy.float().unsqueeze(-1)
                expected = products.sum(1).mean(0) if last else products[rank, 0]
                # Eager BF16 linear rounds each weight VJP before FP32 accumulation.
                rounded = products.bfloat16().float()
                baseline = rounded.sum(1).mean(0) if last else rounded[rank, 0]
                actual = model.weight.grad[0]
                assert actual.dtype == torch.float32
                policy.assert_close(actual, expected, kind="backward", baseline=baseline)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            x = x.flip(1)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["gloo", pytest.param("nccl", marks=pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="NCCL requires two GPUs",
))])
def test_ark_ddp_accumulation(tmp_path, precision_policy, backend):
    torch.multiprocessing.spawn(_check_ark_ddp, args=((tmp_path / "store").as_uri(), precision_policy, backend),
                                nprocs=2)
