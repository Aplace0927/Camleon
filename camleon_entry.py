import os
import sys
from pathlib import Path

import idaapi

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PLUGIN_DIR, "src")
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from src.ida import log
from src.menu import MenuManager
from src.type import TypeManager


class CamleonPlugin(idaapi.plugin_t):
    flags = idaapi.PLUGIN_KEEP
    comment = "Camleon: OCaml analysis plugin for IDA"
    help = "Camleon: OCaml analysis plugin for IDA"
    wanted_name = "Camleon"
    wanted_hotkey = ""
    _menu_manager = None
    _type_manager = None
    _actions: dict = {}

    def init(self):
        log.info("initialized")
        self._menu_manager = MenuManager(Path(PLUGIN_DIR) / "config")
        self._type_manager = TypeManager(Path(PLUGIN_DIR) / "config")
        self._actions = {}
        self._register_actions()
        self._initialize_types()
        self._upgrade_idb_data()
        self._restore_hexrays_views()
        from src.modules import dock  # Phase 2 / U1: reopen the dock if it was open

        dock.restore()
        return idaapi.PLUGIN_KEEP

    def run(self, arg):
        pass

    def term(self):
        self._remove_hexrays_views()
        self._unregister_actions()

    def _remove_hexrays_views(self):
        """Unhook every decompiler pass: their state belongs to the database being closed."""
        try:
            from src.modules import (
                hexrays_ccall,
                hexrays_closure,
                hexrays_exn,
                hexrays_gc,
                hexrays_regs,
                hexrays_untag,
                infer_apply,
            )

            for mod in (
                infer_apply,
                hexrays_exn,
                hexrays_ccall,
                hexrays_closure,
                hexrays_untag,
                hexrays_regs,
            ):  # Phase 2 / N3, S2
                mod.uninstall()
            hexrays_gc.uninstall(persist=False)
            from src.modules import hexrays_tags

            hexrays_tags.uninstall()  # Phase 2 / S8
            from src.modules import hexrays_fields

            hexrays_fields.uninstall()  # Phase 2 / S7
            from src.modules import hexrays_match

            hexrays_match.uninstall()  # Phase 2 / S3
            from src.ida import hx_cmts

            hx_cmts.uninstall()  # Phase 2 / N14
            from src.modules import hexrays_interact

            hexrays_interact.uninstall()  # Phase 2 / U2
        except Exception as exc:  # never break IDA shutdown (contract C4)
            log.error(f"removing Hex-Rays views failed: {exc}")

    def _register_actions(self):
        self._actions = self._menu_manager.build_actions()
        self._menu_manager.register_actions(self._actions)
        self._menu_manager.register_menu_tree(self._actions)

    def _unregister_actions(self):
        if self._menu_manager is None:
            return

        self._menu_manager.delete_menu_tree()
        for action in self._actions.values():
            self._menu_manager.unregister_action(action.name)

    def _initialize_types(self):
        self._type_manager.initialize_types()

    def _upgrade_idb_data(self):
        """Bring an IDB written by an older Camleon up to date (Phase 2 / N4; never raises)."""
        try:
            from src.modules import migrate

            migrate.run()
        except Exception as exc:  # contract C4
            log.error(f"IDB upgrade failed: {exc}")

    def _restore_hexrays_views(self):
        """Re-install the Hex-Rays passes the user left ON in this IDB (WP2.5, WP4.4).

        ``views.restore_all`` hooks them through ``src/ida/hxorder.py``: the order is fixed (N16).
        """
        from src.modules import views

        views.restore_all()


def PLUGIN_ENTRY():
    return CamleonPlugin()
