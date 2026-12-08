import copy
from pathlib import Path

import yaml


def load_params(config):
    """Load FRAME parameters from a YAML path or an in-memory dict.

    A dict is deep-copied so the caller's object is never mutated by the
    entry points, which write runtime keys (e.g. ``project_dir``) into it.

    Args:
        config: Path to a YAML parameters file, or an already-parsed
            parameters dict with a ``Data`` block.

    Returns:
        Parameters dict.

    Raises:
        TypeError: If ``config`` is neither a path nor a dict.
        KeyError: If the parameters have no ``Data`` block.
    """
    if isinstance(config, dict):
        params = copy.deepcopy(config)

    elif isinstance(config, (str, Path)):
        with open(config) as stream:
            params = yaml.safe_load(stream)

    else:
        raise TypeError("config must be a path or a dict, got "
                        f"{type(config).__name__}")

    if "Data" not in params:
        raise KeyError("parameters must contain a `Data` block")

    return params
