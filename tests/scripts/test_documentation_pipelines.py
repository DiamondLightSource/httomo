"""Regression checks for documentation pipeline generation and editing."""

import importlib.util
from pathlib import Path
import stat

import pytest
from ruamel.yaml import YAML
from ruamel.yaml.representer import RepresenterError

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/source/scripts"


@pytest.fixture
def scripts():
    modules = []
    for name in ("execute_pipelines_build", "modify_pipeline"):
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


@pytest.mark.parametrize("trailing_separator", [False, True])
def test_generation_joins_paths_and_creates_output(
    scripts, tmp_path, monkeypatch, trailing_separator
):
    generator, _ = scripts
    backend = tmp_path / "backend"
    directives = backend / "pipelines_full"
    directives.mkdir(parents=True)
    for name in ("b_directive.yaml", "a_directive.yaml"):
        (directives / name).write_text("[]\n")
    calls = []

    def generate(directive, root, destination):
        calls.append((Path(directive).name, root))
        Path(destination).write_text("[]\n")
        return 0

    monkeypatch.setattr(generator, "yaml_pipelines_generator", generate)
    output = tmp_path / "output"
    argument = str(output) + ("/" if trailing_separator else "")
    assert generator.generate_pipelines(argument, backend) == 2
    assert sorted(path.name for path in output.iterdir()) == ["a.yaml", "b.yaml"]
    assert [name for name, _ in calls] == ["a_directive.yaml", "b_directive.yaml"]
    assert all(root == str(backend) for _, root in calls)


@pytest.mark.parametrize("exists", [False, True])
def test_generation_requires_packaged_directives(scripts, tmp_path, exists):
    generator, _ = scripts
    backend = tmp_path / "backend"
    if exists:
        (backend / "pipelines_full").mkdir(parents=True)
    output = tmp_path / "output"
    with pytest.raises((FileNotFoundError, ValueError), match="directives"):
        generator.generate_pipelines(output, backend)
    assert not output.exists()


def test_generation_rejects_duplicate_destinations(scripts, tmp_path):
    generator, _ = scripts
    backend = tmp_path / "backend"
    directives = backend / "pipelines_full"
    directives.mkdir(parents=True)
    for name in ("a.yaml", "a_directive.yaml"):
        (directives / name).write_text("[]\n")
    with pytest.raises(ValueError, match="overwrite"):
        generator.generate_pipelines(tmp_path / "output", backend)
    assert not (tmp_path / "output").exists()


def test_generation_does_not_report_failed_generator_as_success(
    scripts, tmp_path, monkeypatch, capsys
):
    generator, _ = scripts
    backend = tmp_path / "backend"
    directives = backend / "pipelines_full"
    directives.mkdir(parents=True)
    (directives / "example_directive.yaml").write_text("[]\n")
    monkeypatch.setattr(generator, "yaml_pipelines_generator", lambda *args: 1)
    with pytest.raises(RuntimeError, match="generation failed"):
        generator.generate_pipelines(tmp_path / "output", backend)
    assert "has been generated" not in capsys.readouterr().out


def test_modification_preserves_comments_quotes_and_sweep_tags(scripts, tmp_path):
    _, modifier = scripts
    path = tmp_path / "pipeline.yaml"
    path.write_text("""# Pipeline guidance
- method: process
  parameters:
    gain: 1 # Gain guidance
    center: !SweepRange [0, 2, 1]
    strength: !Sweep [1, 2, 3]
    label: "keep quotes"
""")
    modifier.change_value_parameters_method_pipeline(path, ["process"], ["gain"], [2])
    text = path.read_text()
    assert "# Pipeline guidance" in text
    assert "# Gain guidance" in text
    assert '"keep quotes"' in text
    data = YAML(typ="rt").load(text)
    parameters = data[0]["parameters"]
    assert parameters["gain"] == 2
    assert str(parameters["center"].tag) == "!SweepRange"
    assert list(parameters["center"]) == [0, 2, 1]
    assert str(parameters["strength"].tag) == "!Sweep"
    assert list(parameters["strength"]) == [1, 2, 3]


@pytest.mark.parametrize("parameters", ["", "  parameters: null\n"])
def test_modification_initializes_missing_or_null_parameters(
    scripts, tmp_path, parameters
):
    _, modifier = scripts
    path = tmp_path / "pipeline.yaml"
    path.write_text("- method: process\n" + parameters)
    modifier.change_value_parameters_method_pipeline(path, ["process"], ["gain"], [2])
    assert YAML(typ="rt").load(path.read_text())[0]["parameters"] == {"gain": 2}


def test_modification_updates_duplicate_methods_and_multiple_parameters(
    scripts, tmp_path
):
    _, modifier = scripts
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        "- method: process\n  parameters: {}\n- method: process\n  parameters: {}\n"
    )
    path.chmod(0o640)
    modifier.change_value_parameters_method_pipeline(
        path, ["process", "process"], ["gain", "clip"], [2, True], save_result=False
    )
    for step in YAML(typ="rt").load(path.read_text()):
        assert step["parameters"] == {"gain": 2, "clip": True}
        assert step["save_result"] is False
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[]\n",
        "null\n",
        "method: process\n",
        "- invalid\n",
        "- method: process\n  parameters: []\n",
        "- method: process\n  parameters: {}\n---\n- method: extra\n  parameters: {}\n",
    ],
)
def test_invalid_pipeline_is_rejected_without_changes(scripts, tmp_path, text):
    _, modifier = scripts
    path = tmp_path / "pipeline.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        modifier.change_value_parameters_method_pipeline(
            path, ["process"], ["gain"], [2]
        )
    assert path.read_text() == text


@pytest.mark.parametrize("requested", [["absent"], ["process", "absent"]])
def test_unmatched_requests_are_rejected_without_changes(scripts, tmp_path, requested):
    _, modifier = scripts
    path = tmp_path / "pipeline.yaml"
    text = "# keep this\n- method: process\n  parameters: {}\n"
    path.write_text(text)
    with pytest.raises(ValueError, match="not found"):
        modifier.change_value_parameters_method_pipeline(
            path, requested, ["gain"] * len(requested), [2] * len(requested)
        )
    assert path.read_text() == text


@pytest.mark.parametrize(
    "methods,keys,values",
    [([], [], []), (["process"], [], [2]), (["process"], ["gain"], [])],
)
def test_invalid_request_lengths_do_not_change_file(
    scripts, tmp_path, methods, keys, values
):
    _, modifier = scripts
    path = tmp_path / "pipeline.yaml"
    text = "- method: process\n  parameters: {}\n"
    path.write_text(text)
    with pytest.raises(ValueError, match="equal length"):
        modifier.change_value_parameters_method_pipeline(path, methods, keys, values)
    assert path.read_text() == text


def test_serialization_failure_preserves_original(scripts, tmp_path):
    _, modifier = scripts
    path = tmp_path / "pipeline.yaml"
    text = "- method: process\n  parameters: {}\n"
    path.write_text(text)
    with pytest.raises(RepresenterError):
        modifier.change_value_parameters_method_pipeline(
            path, ["process"], ["gain"], [object()]
        )
    assert path.read_text() == text


def test_replace_failure_preserves_original_and_cleans_temporary(
    scripts, tmp_path, monkeypatch
):
    _, modifier = scripts
    path = tmp_path / "pipeline.yaml"
    text = "- method: process\n  parameters: {}\n"
    path.write_text(text)

    def fail(*args):
        raise OSError("replacement failed")

    monkeypatch.setattr(modifier.os, "replace", fail)
    with pytest.raises(OSError, match="replacement failed"):
        modifier.change_value_parameters_method_pipeline(
            path, ["process"], ["gain"], [2]
        )
    assert path.read_text() == text
    assert list(tmp_path.iterdir()) == [path]
