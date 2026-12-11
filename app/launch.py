"""Windowed entry point: show otherwise invisible startup exceptions."""
from pathlib import Path
import sys
import traceback


def main():
    try:
        from app import main as app_main
        app_main()
    except Exception:
        details = traceback.format_exc()
        log = Path(__file__).resolve().parents[1] / "childfacefinder_startup.log"
        message = details
        try:
            log.write_text(details, encoding="utf-8")
            message = f"Child Face Finder could not start.\n\n{details}\nLog: {log}"
        except OSError:
            pass
        if sys.stderr is not None:
            print(message, file=sys.stderr)
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "Child Face Finder - startup error", 0x10)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
