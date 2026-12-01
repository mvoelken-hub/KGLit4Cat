from pathlib import Path

import pytest

from app import cli


def test_command_line_regex_matches_windows_uvicorn_executable() -> None:
    command_line = (
        '"C:\\repo\\backend\\.venv\\Scripts\\uvicorn.exe" '
        "app.main:fastapi_app --host 127.0.0.1 --port 8000 --reload"
    )

    assert cli._command_line_matches(command_line, r"\bapp\.main:fastapi_app\b", regex=True)


def test_command_line_regex_matches_vite_node_launcher() -> None:
    command_line = (
        '"node" "C:\\repo\\frontend\\node_modules\\.bin\\..\\vite\\bin\\vite.js" '
        "--host 127.0.0.1"
    )

    assert cli._command_line_matches(command_line, r"\bnpm(?:\.cmd)?\s+run\s+dev\b|\bvite(?:\.js)?\b", regex=True)


def test_frontend_dependencies_require_build_binaries(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "FRONTEND_DIR", tmp_path)
    bin_dir = tmp_path / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True)

    assert not cli._frontend_dependencies_installed()

    (bin_dir / "tsc").touch()
    assert not cli._frontend_dependencies_installed()

    (bin_dir / "vite").touch()
    assert cli._frontend_dependencies_installed()


def test_resolve_workflow_datasets_supports_exact_glob_absolute_and_dedup(monkeypatch, tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    first = datasets_dir / "first.zip"
    second = datasets_dir / "second.zip"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    monkeypatch.setattr(cli, "DATASETS_DIR", datasets_dir)

    resolved = cli._resolve_workflow_datasets(
        ["first.zip", "*.zip", str(second)],
        all_datasets=False,
    )

    assert resolved == [first.resolve(), second.resolve()]


def test_resolve_workflow_datasets_all(monkeypatch, tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    (datasets_dir / "UV Vis").mkdir(parents=True)
    (datasets_dir / "NMR" / "raw").mkdir(parents=True)
    top_level = datasets_dir / "a.zip"
    in_subfolder = datasets_dir / "UV Vis" / "UV_Vis.zip"
    nested = datasets_dir / "NMR" / "raw" / "spectra.zip"
    ignored = datasets_dir / "UV Vis" / "readme.txt"
    top_level.write_bytes(b"one")
    in_subfolder.write_bytes(b"two")
    nested.write_bytes(b"three")
    ignored.write_text("nope", encoding="utf-8")
    monkeypatch.setattr(cli, "DATASETS_DIR", datasets_dir)

    # Path ordering is case-insensitive on Windows, so compare with the same sort.
    assert cli._resolve_workflow_datasets([], all_datasets=True) == [
        path.resolve() for path in sorted([top_level, in_subfolder, nested])
    ]


def test_resolve_workflow_datasets_missing(monkeypatch, tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    monkeypatch.setattr(cli, "DATASETS_DIR", datasets_dir)

    with pytest.raises(cli.typer.BadParameter, match="Dataset not found"):
        cli._resolve_workflow_datasets(["missing.zip"], all_datasets=False)


def test_build_multipart_file_body_contains_zip_file(tmp_path: Path) -> None:
    dataset = tmp_path / "sample.zip"
    dataset.write_bytes(b"zip-bytes")

    body, content_type = cli._build_multipart_file_body(
        "file",
        dataset,
        boundary="BOUNDARY",
    )

    assert content_type == "multipart/form-data; boundary=BOUNDARY"
    assert b'name="file"; filename="sample.zip"' in body
    assert b"Content-Type: application/zip" in body
    assert b"zip-bytes" in body
    assert body.endswith(b"--BOUNDARY--\r\n")


def test_poll_status_returns_completed(monkeypatch) -> None:
    monkeypatch.setattr(cli, "_get_json_url", lambda _url, timeout=30: (200, {"status": "completed"}, None))

    assert cli._poll_status("http://example.test", label="stage", poll_interval=0.5, timeout=1) == {
        "status": "completed"
    }


def test_poll_status_raises_on_crashed(monkeypatch) -> None:
    monkeypatch.setattr(cli, "_get_json_url", lambda _url, timeout=30: (200, {"status": "crashed"}, None))

    with pytest.raises(RuntimeError, match="crashed"):
        cli._poll_status("http://example.test", label="stage", poll_interval=0.5, timeout=1)


@pytest.mark.parametrize(
    ("requested", "registered", "expected"),
    [
        ("dca-ap-plus", ["dca-ap-plus", "other"], "dca-ap-plus"),
        (None, ["other", cli.DEFAULT_PROFILE_IDENTIFIER], cli.DEFAULT_PROFILE_IDENTIFIER),
        (None, ["dca-ap-plus"], "dca-ap-plus"),
    ],
)
def test_resolve_workflow_profile_picks_registered_profile(requested, registered, expected) -> None:
    assert cli._resolve_workflow_profile(requested, registered) == expected


@pytest.mark.parametrize(
    ("requested", "registered", "message"),
    [
        ("missing", ["dca-ap-plus"], "Profile 'missing' is not registered. Registered profiles: dca-ap-plus"),
        (None, [], "No extraction profile is registered"),
        (None, ["a", "b"], "choose one with --profile: a, b"),
    ],
)
def test_resolve_workflow_profile_rejects_unusable_choice(requested, registered, message) -> None:
    with pytest.raises(cli.typer.BadParameter, match=message):
        cli._resolve_workflow_profile(requested, registered)


def test_registered_profile_identifiers_reads_profile_list(monkeypatch) -> None:
    payload = [{"identifier": "dca-ap-plus"}, {"identifier": "other"}, {"source": "no-id"}]
    monkeypatch.setattr(cli, "_get_json_url", lambda _url, timeout=30: (200, payload, None))

    assert cli._registered_profile_identifiers() == ["dca-ap-plus", "other"]


def test_run_workflow_dataset_waits_for_grounding_before_fetching_result(monkeypatch, tmp_path: Path) -> None:
    events: list[str] = []

    def fake_poll(_url, *, label, **_kwargs):
        events.append(f"poll:{label}")
        return {"status": "completed", "has_chunks": True}

    def fake_get(url, timeout=5):
        events.append("get:" + url.split("/api/v1/", 1)[1].split("?", 1)[0])
        return 200, {"status": "completed"}, None

    monkeypatch.setattr(cli, "_post_multipart_file_url", lambda _url, _path: (201, {"id": "pkg"}, None))
    monkeypatch.setattr(cli, "_post_json_url", lambda *_args, **_kwargs: (202, {"status": "running"}, None))
    monkeypatch.setattr(cli, "_post_query_url", lambda *_args, **_kwargs: (202, {"status": "running"}, None))
    monkeypatch.setattr(cli, "_poll_status", fake_poll)
    monkeypatch.setattr(cli, "_get_json_url", fake_get)

    record = cli._run_workflow_dataset(
        tmp_path / "dataset.zip",
        profile="dca-ap-plus",
        qualitative_vocab=None,
        chunking_strategy="semantic",
        buffer_window_size=1,
        semantic_chunking_threshold=95.0,
        fixed_tokens_per_chunk=1024,
        min_tokens_per_chunk=128,
        max_tokens_per_chunk=1024,
        poll_interval=0.5,
        timeout=0,
        resume=False,
        force_rerun=False,
        chat_model="gemma4:26b",
    )

    assert record["status"] == "completed"
    assert events.index("poll:grounding") < events.index("get:extraction/results/pkg")
