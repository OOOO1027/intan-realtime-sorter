"""用临时目录和假程序检查 Windows 分发包流程，实际 EXE 在 Windows 上验收。"""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import pytest


@pytest.fixture()
def builder(tmp_path, monkeypatch):
    pytest.importorskip("tomllib", reason="Windows 打包脚本需要 Python 3.11")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_windows

    monkeypatch.setattr(build_windows, "ROOT", tmp_path)
    monkeypatch.setenv("GITHUB_REF", "refs/pull/17/merge")
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"')
    return build_windows


def test_release_tag_must_match_stable_version(builder, monkeypatch):
    monkeypatch.setenv("GITHUB_REF", "refs/tags/v1.2.3")
    assert builder._version() == "1.2.3"
    monkeypatch.setenv("GITHUB_REF", "refs/tags/v1.2.4")
    with pytest.raises(ValueError, match="不匹配"):
        builder._version()
    (builder.ROOT / "pyproject.toml").write_text('[project]\nversion = "1.2.4.dev0"')
    monkeypatch.setenv("GITHUB_REF", "refs/tags/v1.2.4.dev0")
    with pytest.raises(ValueError, match="正式版本"):
        builder._version()
    monkeypatch.setenv("GITHUB_REF", "refs/pull/17/merge")
    assert builder._version() == "1.2.4.dev0"


def test_archive_keeps_relative_links_and_only_writes_verified_output(builder, monkeypatch):
    root = builder.ROOT
    (root / "docs/images").mkdir(parents=True)
    for name in builder.DOCUMENTS:
        (root / name).write_text("guide")
    (root / "docs/images/ui.png").write_bytes(b"placeholder")
    (root / "docs/unrelated.md").write_text("excluded")

    def freeze(workspace):
        bundle = workspace / "dist/app"
        bundle.mkdir(parents=True)
        (bundle / "IntanRealtimeSorter.exe").write_bytes(b"placeholder")
        return bundle

    calls = []

    def fake_run(cmd, *, cwd, env, timeout, check, **kwargs):
        assert cwd.name == "解压 验收"
        assert Path(cmd[0]).is_file() and Path(cmd[0]).parent == cwd
        assert check and timeout > 0 and env["QT_QPA_PLATFORM"] == "offscreen"
        calls.append(cmd[1])
        output = {
            "--version": "app 1.2.3",
            "--list-sorters": "pca_gmm_online spatial_pca_gmm threshold_only spikeinterface_hybrid",
            "--mock": "ok",
            "--smoke-ui": "UI smoke passed",
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=output[cmd[1]])

    monkeypatch.setattr(builder, "_freeze", freeze)
    monkeypatch.setattr(subprocess, "run", fake_run)
    result = builder.build(root / "dist")
    assert calls == ["--version", "--list-sorters", "--mock", "--smoke-ui"]
    with zipfile.ZipFile(result) as archive:
        assert set(archive.namelist()) == {
            *builder.DOCUMENTS,
            "IntanRealtimeSorter.exe",
        }
    with pytest.raises(FileExistsError):
        builder.build(root / "dist")
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, stdout="app 1.1.0")
    )
    with pytest.raises(ValueError, match="版本"):
        builder.build(root / "other")
    assert not (root / "other").exists()


def test_real_delivery_documents_and_links_in_archive(tmp_path, monkeypatch):
    import posixpath
    import re

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_windows

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    archive = tmp_path / "test.zip"
    build_windows._archive(bundle, archive)
    with zipfile.ZipFile(archive) as out:
        files = set(out.namelist())
        assert "docs/hardware-profile.md" not in files
        assert {"docs/images/workbench.png", "docs/images/grid64.png"} <= files
        for name in files:
            if name.endswith(".png"):
                assert out.read(name).startswith(b"\x89PNG\r\n\x1a\n")
            if not name.endswith(".md"):
                continue
            content = out.read(name).decode("utf-8")
            for link in re.findall(r"\]\(([^)]+)\)", content):
                if link.startswith(("https://", "http://", "#")):
                    continue
                target = posixpath.join(posixpath.dirname(name), link.split("#")[0])
                assert posixpath.normpath(target) in files, (name, link)
