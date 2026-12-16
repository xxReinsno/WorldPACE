"""Use the real native CLI and trainer, after registering our experiments."""

import runpy

from paforcing3.register import register

if __name__ == "__main__":
    register()
    runpy.run_module("cosmos_framework.scripts.train", run_name="__main__")
