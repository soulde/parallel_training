import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


_MODULE_PATH = Path(__file__).parents[1] / "src/parallel_asset/parallel_asset/newton_runtime.py"
_SPEC = importlib.util.spec_from_file_location("newton_runtime_under_test", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
newton_runtime = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(newton_runtime)


def test_register_importer_schemas_accepts_supported_usd_26_8(monkeypatch) -> None:
    fake_usd = SimpleNamespace(GetVersion=lambda: (0, 26, 8))
    fake_plug = SimpleNamespace(Registry=lambda: SimpleNamespace(RegisterPlugins=lambda _path: None))
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(Plug=fake_plug, Usd=fake_usd))
    monkeypatch.setattr(newton_runtime.Path, "glob", lambda _self, _pattern: [])
    monkeypatch.setattr(newton_runtime, "install_mjcf_ball_limits", lambda: None)

    newton_runtime.register_importer_schemas()
