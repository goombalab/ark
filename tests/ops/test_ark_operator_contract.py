"""Ark operator imports and static production dispatch contracts."""

import ast
import pathlib

import fla.layers.ark as ark_module


def test_operator_imports_from_owning_packages():
    from fla.ops.ark import ArkState, LogArkState
    from fla.ops.ark.log_state_recurrence import fused_decode_step_logstate
    from fla.ops.simple_gla import fused_recurrent_simple_gla, parallel_simple_gla

    assert ArkState is LogArkState
    assert all(callable(operator) for operator in (
        fused_decode_step_logstate,
        fused_recurrent_simple_gla,
        parallel_simple_gla,
    ))


FORBIDDEN_LEAF_NAMES = {
    "chunk_simple_gla_numden",
    "fused_chunk_simple_gla",
    "fused_decode_step",
    "fused_decode_step_tma",
    "fused_forgetting_tall_attention_decode_one_step",
    "packed_attention_decode_one_step",
    "fused_recurrent_simple_gla_decode_fused",
    "persistent_decode_baseline",
}


def _repo_root() -> pathlib.Path:
    # tests/ops/<file> -> repo root is parents[2]
    return pathlib.Path(__file__).resolve().parents[2]


def _production_files():
    root = _repo_root()
    files = [root / "fla" / "layers" / "ark.py"]
    files += sorted((root / "fla" / "models" / "ark").glob("*.py"))
    files.append(root / "fla" / "ops" / "ark" / "attention.py")
    return [f for f in files if f.exists()]


def _referenced_leaf_names(tree: ast.AST):
    """Every symbol referenced by name in the module (imports, Name, Attribute)."""
    leaves = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                leaves.add(a.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                leaves.add(mod.split(".")[-1])
            for a in node.names:
                leaves.add(a.name.split(".")[-1])
        elif isinstance(node, ast.Name):
            leaves.add(node.id)
        elif isinstance(node, ast.Attribute):
            leaves.add(node.attr)
    return leaves


def test_no_obsolete_decode_reference_in_production_model_code():
    offenders = {}
    files = _production_files()
    assert files, "no production Ark files found"
    for f in files:
        leaves = _referenced_leaf_names(ast.parse(f.read_text()))
        bad = sorted(FORBIDDEN_LEAF_NAMES & leaves)
        if bad:
            offenders[str(f.relative_to(_repo_root()))] = bad
    assert not offenders, (
        "Production model code must not import or reference obsolete decode operators "
        f"(one of {sorted(FORBIDDEN_LEAF_NAMES)}). Found references: {offenders}. "
        "Archived raw kernels live on the fused-raw-normalized-recurrence branch.")


def test_stable_branch_paths_have_no_environment_dispatch():
    import inspect

    import fla.models.ark.modeling_ark as model_module
    import fla.models.ark.ark_aux_loss as aux_module
    import tests.ops.logstate_blend_reference as blend_module
    import fla.ops.ark.auxiliary.alignment_budget as fused_aux_module
    import fla.ops.ark.log_state_recurrence.chunk as prefill_module

    for module in (
        ark_module,
        model_module,
        prefill_module,
        blend_module,
        aux_module,
        fused_aux_module,
    ):
        source = inspect.getsource(module)
        assert "os.environ" not in source, module.__name__
        assert "os.getenv" not in source, module.__name__
