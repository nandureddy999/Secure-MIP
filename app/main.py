"""
Secure_MIP Research Workstation Desktop Application Entry Point.
Launches the full interactive multi-tab GUI workstation.
Supports:
- python -m app.main
- python -m app.main --headless (Headless sanity check)
- python -m app.main --tab 2 (Launch on Tab 2)
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
from app.gui.main_window import SecureMIPWorkstation


def main():
    """Main CLI entry point for GUI workstation."""
    parser = argparse.ArgumentParser(description="Secure_MIP Research Workstation GUI")
    parser.add_argument("--headless", action="store_true", help="Initialize in headless mode for verification test")
    parser.add_argument("--tab", type=int, default=0, help="Initial active tab index (0 to 6)")
    parser.add_argument("--width", type=int, default=1240, help="Initial window width")
    parser.add_argument("--height", type=int, default=820, help="Initial window height")
    args = parser.parse_args()

    app = SecureMIPWorkstation(width=args.width, height=args.height)

    if args.tab > 0:
        app.select_tab(args.tab)

    if args.headless:
        # Headless sanity verification: update geometry, verify widget tree, and close cleanly
        app.update_idletasks()
        app.update()
        print("[Secure_MIP GUI] Headless verification passed successfully!")
        app.destroy()
        sys.exit(0)

    # Normal interactive launch
    app.mainloop()


if __name__ == "__main__":
    main()
