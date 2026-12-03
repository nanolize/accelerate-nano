"""fsdp2_prepare_model: a model that is already fully sharded is handed back as it is."""

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule, fully_shard

from accelerate import Accelerator
from accelerate.utils.fsdp_utils import fsdp2_prepare_model


def test_already_sharded_model_is_returned_without_being_prepared_again():
    accelerator = Accelerator(cpu=True)
    started_here = not dist.is_initialized()
    if started_here:
        # a single-process group kept in this process, with no rendezvous over the network
        dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.5)
        fully_shard(model)
        assert isinstance(model, FSDPModule)
        names_before = [name for name, _ in model.named_parameters()]

        prepared = fsdp2_prepare_model(accelerator, model)

        assert isinstance(prepared, FSDPModule)
        assert isinstance(prepared, torch.nn.Sequential)
        assert prepared == model
        assert [name for name, _ in prepared.named_parameters()] == names_before
        assert names_before == ["0.weight", "0.bias", "1.weight", "1.bias"]
        # the children were not sharded on their own by a second preparation
        assert [isinstance(child, FSDPModule) for child in prepared.children()] == [False, False]
        out = prepared(torch.ones(1, 2))
        assert tuple(out.shape) == (1, 1)
        assert float(out.detach().cpu().sum()) == 2.0

        # and once more: the same outcome on a repeated call
        again = fsdp2_prepare_model(accelerator, prepared)
        assert again == model
        assert isinstance(again, FSDPModule)
    finally:
        if started_here:
            dist.destroy_process_group()
