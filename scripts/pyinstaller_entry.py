"""PyInstaller 独立打包入口脚本（强制 UTF-8 标准流并使用绝对导入启动主程序）。"""

import sys

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from intan_realtime_sorter.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
