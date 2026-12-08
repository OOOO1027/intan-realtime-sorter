"""PyInstaller 独立打包入口脚本（使用绝对导入启动主程序）。"""

from intan_realtime_sorter.app import main

if __name__ == "__main__":
    raise SystemExit(main())
