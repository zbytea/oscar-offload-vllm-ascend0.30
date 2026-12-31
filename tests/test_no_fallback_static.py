"""Guard production hooks and the v0.30 source references used by CPU tests."""
import ast
from pathlib import Path
import re

from reference_paths import ASCEND, VLLM

ROOT = Path(__file__).resolve().parents[1]


def test_production_cannot_import_test_oracle():
    for path in (ROOT / "oscar_ascend").rglob("*.py"):
        if path.name == "reference.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").endswith("reference"), path
            if isinstance(node, ast.Import):
                assert all(not item.name.endswith("reference") for item in node.names), path


def test_no_silent_exception_swallowing():
    # Only the diagnostic recorder's close() on an already failing step
    # may preserve a prior exception without producing a second error.
    optional_io = {
        ("startup_threads", "available_cpus"): "(OSError, ValueError, StopIteration)",
        ("startup_threads", "available_memory"): "(OSError, ValueError, StopIteration)",
        ("profile_engines", "read_tasks"): "(OSError, csv.Error, UnicodeError)",
        ("profile_native", "capture_rank"): "(ValueError, OSError, AttributeError)",
        ("profile_recovery", "resume"): "ProcessLookupError",
        ("profile_recovery", "export_capture"): "ProcessLookupError",
        ("experiments/run_camodel_arm", "signal_group"): "ProcessLookupError",
        ("experiments/replay_shared_fp32", "quiet_own_dumps"): "OSError",
        ("experiments/stream_camodel_markers", "main"): "ProcessLookupError",
    }
    for folder in ("oscar_ascend", "tools"):
        for path in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Try):
                    continue
                for handler in node.handlers:
                    if not all(isinstance(stmt, ast.Pass) for stmt in handler.body):
                        continue
                    caught = ast.unparse(handler.type) if handler.type else ""
                    function = min(
                        (f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                         and f.lineno <= handler.lineno <= f.end_lineno),
                        key=lambda f: f.end_lineno - f.lineno)
                    module = path.relative_to(ROOT / folder).with_suffix("").as_posix()
                    if folder == "tools":
                        assert optional_io.get((module, function.name)) == caught, (path, handler.lineno)
                    else:
                        assert (module == "internal_breakdown" and function.name == "end_step"
                                and caught == "BaseException"
                                and [ast.unparse(stmt) for stmt in node.body] == ["self.close()"]), (
                                    path, handler.lineno)


def test_online_hooks_do_not_copy_device_data_to_host():
    # CPU query boundaries, length mirrors and mask staging in v0.30.
    # Match both the helper and the expression so new reads stay visible.
    host_calls = {
        ("current_attention", "current_cumulative_lengths"): {"starts[:metadata.num_reqs + 1].tolist()"},
        ("metadata", "from_common"): {"upper[:rows].tolist()", "cpu_starts[:rows + 1].tolist()"},
        ("mixed_decode_split", "plan_mixed_decode"): {"starts[:metadata.num_reqs + 1].tolist()"},
        ("mixed_decode_split", "_slice_metadata"): {"cpu[1:].tolist()"},
        ("current_only_dispatch", "dispatch_current_suffix"): {"cpu_starts[1:].tolist()"},
        ("mixed_attention", "compact"): {"cpu.tolist()", "cpu[1:].tolist()", "lengths.tolist()"},
        ("mixed_attention", "masked_decode"): {"staging.numpy()"},
        ("draft_discard", "finish_native_draft_metadata"): {"lengths.tolist()"},
        # Isolated diagnostics read status and ticks only outside graph capture.
        ("c16_breakdown", "_compare"): {"torch.all(original_args[13] == 0).item()"},
        ("c16_breakdown", "paired"): {"ticks.cpu()", "ticks.cpu().tolist()"},
    }
    for path in (ROOT / "oscar_ascend/integration").rglob("*.py"):
        tree = ast.parse(path.read_text())
        functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        guarded_mirrors = {
            "current_attention": ("current_cumulative_lengths", "starts.device.type"),
            "draft_discard": ("finish_native_draft_metadata", "lengths.device.type"),
        }
        if path.stem in guarded_mirrors:
            function, device = guarded_mirrors[path.stem]
            mirror = next(f for f in functions if f.name == function)
            assert any(isinstance(node, ast.Compare)
                       and ast.unparse(node.left) == device
                       and isinstance(node.ops[0], ast.NotEq)
                       and ast.literal_eval(node.comparators[0]) == "cpu"
                       for node in ast.walk(mirror))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr in {"cpu", "numpy", "item", "tolist"}:
                owner = min((f for f in functions if f.lineno <= node.lineno <= f.end_lineno),
                            key=lambda f: f.end_lineno - f.lineno)
                assert ast.unparse(node) in host_calls.get((path.stem, owner.name), set()), (
                    path, node.lineno, ast.unparse(node))
            if node.func.attr == "to":
                args = [*node.args, *(kw.value for kw in node.keywords if kw.arg == "device")]
                assert not any(isinstance(a, ast.Constant) and a.value == "cpu" for a in args), path


def test_shell_scripts_do_not_copy_or_modify_native_sources():
    for path in (ROOT / "scripts").glob("*.sh"):
        source = path.read_text()
        assert "set -euo pipefail" in source
        assert not re.search(r"(?:^|[;\s])cp(?:\s|$)", source), path
        assert not any("<<" in line and "|" in line for line in source.splitlines()), path


def test_native_references_use_pinned_release():
    # Keep tests independent of any older checkouts next to the submodules.
    roots = (VLLM, ASCEND)
    assert all((ROOT / root / "__init__.py").is_file() for root in roots)
    for path in (ROOT / "tests").rglob("*.py"):
        if path == ROOT / "tests/reference_paths.py":
            continue
        for source in re.findall(r"references/vllm[^\s'\"]*/", path.read_text()):
            assert source.startswith(roots), (path, source)
