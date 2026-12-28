"""PyInstaller entrypoint for the Web UI & OBS Dock server."""
import sys
from app.server import run_server

if __name__ == "__main__":
    no_browser = "--no-browser" in sys.argv
    run_server(open_browser=not no_browser)
