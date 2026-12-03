"""enable/disable_fsdp_ram_efficient_loading: the environment variables they set."""

import os

import pytest

from accelerate.utils import FullyShardedDataParallelPlugin
from accelerate.utils.fsdp_utils import (
    disable_fsdp_ram_efficient_loading,
    enable_fsdp_ram_efficient_loading,
)


USE_FSDP = "ACCELERATE_USE_FSDP"
RAM_EFFICIENT = "FSDP_CPU_RAM_EFFICIENT_LOADING"


@pytest.fixture
def clean_env():
    """Run with both variables unset, and put the environment back afterwards."""
    saved = {name: os.environ.get(name) for name in (USE_FSDP, RAM_EFFICIENT)}
    for name in saved:
        os.environ.pop(name, None)
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def test_enable_sets_both_variables_when_unset(clean_env):
    assert enable_fsdp_ram_efficient_loading() is None
    assert os.environ[USE_FSDP] == "True"
    assert os.environ[RAM_EFFICIENT] == "True"


@pytest.mark.parametrize("existing", ["false", "true", "", "0"])
def test_enable_keeps_an_existing_use_fsdp_value(clean_env, existing):
    os.environ[USE_FSDP] = existing
    enable_fsdp_ram_efficient_loading()
    assert os.environ[USE_FSDP] == existing
    assert os.environ[RAM_EFFICIENT] == "True"


def test_enable_overwrites_an_existing_ram_efficient_value(clean_env):
    os.environ[RAM_EFFICIENT] = "False"
    enable_fsdp_ram_efficient_loading()
    assert os.environ[RAM_EFFICIENT] == "True"


def test_disable_sets_only_the_ram_efficient_variable(clean_env):
    assert disable_fsdp_ram_efficient_loading() is None
    assert os.environ[RAM_EFFICIENT] == "False"
    assert USE_FSDP not in os.environ


def test_disable_overwrites_true_and_leaves_use_fsdp(clean_env):
    os.environ[RAM_EFFICIENT] = "True"
    os.environ[USE_FSDP] = "custom"
    disable_fsdp_ram_efficient_loading()
    assert os.environ[RAM_EFFICIENT] == "False"
    assert os.environ[USE_FSDP] == "custom"


def test_enable_then_disable_then_enable_sequence(clean_env):
    enable_fsdp_ram_efficient_loading()
    assert (os.environ[USE_FSDP], os.environ[RAM_EFFICIENT]) == ("True", "True")

    disable_fsdp_ram_efficient_loading()
    # disabling does not take back the FSDP switch that enabling set
    assert (os.environ[USE_FSDP], os.environ[RAM_EFFICIENT]) == ("True", "False")

    disable_fsdp_ram_efficient_loading()
    assert (os.environ[USE_FSDP], os.environ[RAM_EFFICIENT]) == ("True", "False")

    enable_fsdp_ram_efficient_loading()
    enable_fsdp_ram_efficient_loading()
    assert (os.environ[USE_FSDP], os.environ[RAM_EFFICIENT]) == ("True", "True")


def test_plugin_built_afterwards_follows_the_switch(clean_env):
    enable_fsdp_ram_efficient_loading()
    assert FullyShardedDataParallelPlugin(fsdp_version=2).cpu_ram_efficient_loading is True

    disable_fsdp_ram_efficient_loading()
    assert FullyShardedDataParallelPlugin(fsdp_version=2).cpu_ram_efficient_loading is False
