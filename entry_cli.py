"""PyInstaller entrypoint for headless one-click pre-stream alignment."""
import sys
import time
from app.cli import main

if __name__ == "__main__":
    no_pause = "--no-pause" in sys.argv
    rc = 1
    try:
        rc = main()
    except Exception as exc:
        print(f"\n[对齐失败] {exc}")
        rc = 1

    if not no_pause:
        if rc == 0:
            print("\n对齐完成！3 秒后自动关闭窗口（或直接按回车退出）...")
            time.sleep(3.0)
        else:
            input("\n按回车键退出...")
    sys.exit(rc)
