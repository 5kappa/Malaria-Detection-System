"""Source identity covers nested implementations without normalizing bytes."""

import hashlib
from pathlib import Path

import pytest

from malaria_detection.classical.classical_search import _source_code_identity
from malaria_detection.cnn.cnn_stability_runner import _source_identity
from malaria_detection.finalization.final_refit_runner import _source_code_fingerprint


@pytest.fixture(params=["classical", "cnn", "final"])
def scanner(request):
    functions = {
        "classical": _source_code_identity,
        "cnn": _source_identity,
        "final": _source_code_fingerprint,
    }

    def fingerprint(root):
        result = functions[request.param](root)
        return result if isinstance(result, str) else result["source_code_fingerprint"]

    return request.param, fingerprint


def write_tree(root: Path, *, nested: bool = True, reverse: bool = False):
    files = {"src/malaria_detection/z.py": b"z = 1\r\n"}
    if nested:
        files["src/malaria_detection/group/a.py"] = b"a = 2\r\n"
    files["configs/pipeline.json"] = b"{}\n"
    files["requirements.txt"] = b"numpy\n"
    for relative in reversed(list(files)) if reverse else files:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[relative])
    return files


def test_source_identity_matches_ordered_relative_paths_and_raw_bytes(tmp_path, scanner):
    name, fingerprint = scanner
    files = write_tree(tmp_path)
    paths = sorted(path for path in files if path.endswith(".py"))
    if name == "classical":
        paths += ["configs/pipeline.json", "requirements.txt"]
    elif name == "cnn":
        paths += ["requirements.txt", "configs/pipeline.json"]
    digest = hashlib.sha256()
    for relative in paths:
        digest.update(relative.encode("utf-8") + b"\0" + files[relative] + b"\0")
    assert fingerprint(tmp_path) == digest.hexdigest()


@pytest.mark.parametrize("change", ["bytes", "add", "delete", "rename", "line_endings"])
def test_nested_source_changes_invalidate_identity(tmp_path, scanner, change):
    _, fingerprint = scanner
    write_tree(tmp_path)
    original = fingerprint(tmp_path)
    nested = tmp_path / "src/malaria_detection/group/a.py"
    if change == "bytes":
        nested.write_bytes(b"a = 3\r\n")
    elif change == "add":
        nested.with_name("b.py").write_bytes(b"b = 1\n")
    elif change == "delete":
        nested.unlink()
    elif change == "rename":
        nested.rename(nested.with_name("renamed.py"))
    else:
        nested.write_bytes(nested.read_bytes().replace(b"\r\n", b"\n"))
    assert fingerprint(tmp_path) != original


def test_source_identity_is_independent_of_creation_order_and_checkout(tmp_path, scanner):
    _, fingerprint = scanner
    first, second = tmp_path / "first", tmp_path / "second"
    write_tree(first)
    write_tree(second, reverse=True)
    assert fingerprint(first) == fingerprint(second)


def test_flat_source_identity_preserves_previous_hashing_contract(tmp_path, scanner):
    name, fingerprint = scanner
    write_tree(tmp_path, nested=False)
    paths = sorted((tmp_path / "src/malaria_detection").glob("*.py"))
    if name == "classical":
        paths += [tmp_path / "configs/pipeline.json", tmp_path / "requirements.txt"]
    elif name == "cnn":
        paths += [tmp_path / "requirements.txt", tmp_path / "configs/pipeline.json"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(tmp_path).as_posix().encode("utf-8"))
        digest.update(b"\0" + path.read_bytes() + b"\0")
    assert fingerprint(tmp_path) == digest.hexdigest()
