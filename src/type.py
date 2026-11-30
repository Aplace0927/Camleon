from pathlib import Path
import importlib
import tomllib
from typing import Mapping

from src.ida import log


class TypeManager:
    """Manages OCaml type information and definitions in IDA."""

    def __init__(self, config_dir: str | Path):
        if isinstance(config_dir, str):
            config_dir = Path(config_dir)
        self.config_dir = config_dir
        self.type_config = self._load_toml(self.config_dir / "types.toml")

    def _load_toml(self, file_path: Path) -> Mapping[str, object]:
        with open(file_path, "rb") as f:
            return tomllib.load(f)

    def initialize_types(self) -> bool:
        """Run every ``plugin_initialize`` in file order; True if all succeeded."""
        all_ok = True
        for key, value in self.type_config.items():
            if not isinstance(value, Mapping):
                continue

            class_ref = str(value.get("class") or "").strip()
            if not class_ref:
                raise ValueError(
                    f"Type '{key}' is missing a 'class' reference in the configuration"
                )

            if ":" not in class_ref:
                raise ValueError(
                    f"Type '{key}' has an invalid 'class' reference format: '{class_ref}'. Expected 'module:ClassName'."
                )

            module_name, class_name = class_ref.split(":", 1)
            module = importlib.import_module(module_name)
            cls = getattr(module, class_name)

            if not isinstance(cls, type):
                raise TypeError(
                    f"Referenced object '{class_ref}' for type '{key}' is not a class"
                )

            plugin_init = getattr(cls, "plugin_initialize", None)
            if not callable(plugin_init):
                raise TypeError(
                    f"Class '{class_ref}' for type '{key}' has no callable 'plugin_initialize'"
                )

            # Call the classmethod to perform runtime/type registration.
            if plugin_init():
                log.debug(f"initialized type '{key}' -> {class_ref}")
            else:
                all_ok = False
                log.error(f"failed to initialize type '{key}' with class '{class_ref}'")
        return all_ok
