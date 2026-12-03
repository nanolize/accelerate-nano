import importlib.metadata
import subprocess
import sys


def install_xla(upgrade: bool = False):
    ipython = sys.modules.get("IPython")
    if ipython is None or "google.colab" not in str(ipython.get_ipython()):
        raise RuntimeError("`install_xla` utility works only on google colab.")
    if upgrade:
        subprocess.run(["pip", "install", "-U", "torch"], check=True)
    version = importlib.metadata.version("torch").rpartition(".")[0]
    wheel = f"https://storage.googleapis.com/tpu-pytorch/wheels/colab/torch_xla-{version}-cp37-cp37m-linux_x86_64.whl"
    subprocess.run(["pip", "install", wheel], check=True)
