"""在 Windows 上用 Python 3.11 打包，并在独立目录运行解压后的程序。"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = "IntanRealtimeSorter"
DOCUMENTS = (
    "LICENSE",
    "README.md",
    "docs/user-guide.md",
    "docs/lab-checklist.md",
    "docs/benchmark.md",
    "docs/benchmark-example.json",
    "docs/images/workbench.png",
    "docs/images/grid64.png",
)


def _version() -> str:
    import tomllib  # 打包使用 Python 3.11，应用仍支持 Python 3.10。

    with (ROOT / "pyproject.toml").open("rb") as handle:
        version = tomllib.load(handle)["project"]["version"]
    if not re.fullmatch(r"[0-9][A-Za-z0-9._+-]*", version):
        raise ValueError(f"无效的打包版本号 {version!r}")
    tag = os.environ.get("GITHUB_REF", "")
    if tag.startswith("refs/tags/"):
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
            raise ValueError(f"仅正式版本 X.Y.Z 可发布，当前为 {version}")
        if tag != f"refs/tags/v{version}":
            raise ValueError(f"标签 {tag} 与项目版本 v{version} 不匹配")
    return version


def _freeze(workspace: Path) -> Path:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--onedir",
            "--name",
            APP,
            "--distpath",
            str(workspace / "dist"),
            "--workpath",
            str(workspace / "build"),
            "--specpath",
            str(workspace),
            "--collect-submodules",
            "intan_realtime_sorter",
            "--copy-metadata",
            "intan-realtime-sorter",
            "--collect-all",
            "pyqtgraph",
            "--hidden-import",
            "sklearn.utils._typedefs",
            "--hidden-import",
            "sklearn.neighbors._partition_nodes",
            str(ROOT / "scripts" / "pyinstaller_entry.py"),
        ],
        cwd=workspace,
        check=True,
    )
    return workspace / "dist" / APP


def _archive(bundle: Path, archive: Path) -> None:
    # 只加入指定文档及截图。保留仓库相对路径，不遍历样本或工作目录。
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as out:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                out.write(path, path.relative_to(bundle))
        for name in DOCUMENTS:
            out.write(ROOT / name, name)


def _verify(extracted: Path, version: str) -> None:
    exe = extracted / f"{APP}.exe"
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "QT_PLUGIN_PATH", "VIRTUAL_ENV"):
        env.pop(name, None)
    env.update(PYTHONUTF8="1", QT_QPA_PLATFORM="offscreen")

    def run(*args: str) -> str:
        proc = subprocess.run(
            [str(exe), *args],
            cwd=extracted,
            env=env,
            timeout=120,
            check=True,
            stdout=subprocess.PIPE,
            encoding="utf-8",
        )
        print(proc.stdout, flush=True)
        return proc.stdout

    if run("--version").split()[-1:] != [version]:
        raise ValueError(f"可执行程序版本与项目版本 {version} 不一致")
    plugins = run("--list-sorters")
    for name in ("pca_gmm_online", "threshold_only", "spatial_pca_gmm", "spikeinterface_hybrid"):
        if name not in plugins:
            raise RuntimeError(f"打包后缺少分选插件 {name}")
    run("--mock", "--seconds", "0.8", "--channels", "4", "--sorter", "pca_gmm_online")
    if "UI smoke passed" not in run("--smoke-ui"):
        raise RuntimeError("界面自检未返回成功标志")


def build(output_dir: Path) -> Path:
    version = _version()
    destination = output_dir / f"{APP}-v{version}-win64.zip"
    if destination.exists():
        raise FileExistsError(f"已存在 {destination}，请另选 --output-dir")
    with tempfile.TemporaryDirectory(prefix="intan-build-") as temporary:
        workspace = Path(temporary)
        archive = workspace / destination.name
        _archive(_freeze(workspace), archive)
        extracted = workspace / "解压 验收"
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(extracted)
        _verify(extracted, version)
        output_dir.mkdir(parents=True, exist_ok=True)
        with archive.open("rb") as source, destination.open("xb") as target:
            shutil.copyfileobj(source, target)
    return destination


if __name__ == "__main__":
    # Windows 重定向时常用系统代码页，校验日志和错误信息含中文。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    if (
        sys.platform != "win32"
        or sys.maxsize <= 2**32
        or platform.machine().lower() not in {"amd64", "x86_64"}
    ):
        parser.error("请在 x64 Windows 上构建 win64 程序")
    if sys.version_info < (3, 11):
        parser.error("打包脚本需要 Python 3.11 或更高版本")
    print(build(args.output_dir))
