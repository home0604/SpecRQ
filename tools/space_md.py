"""Render configs/search_space.toml (the E11 search-space source of truth) into configs/search_space.md.

Usage: python3 tools/space_md.py            write configs/search_space.md (refuses if the renderer would drop a toml value)
       python3 tools/space_md.py --check    exit 1 if the md is out of date or a toml value is not rendered
       python3 tools/space_md.py --src X --dst Y   other toml / md (tests)
Needs python >= 3.11 (tomllib). Thin CLI wrapper: loader / status checks / renderer live in specrq/space/.
"""
import argparse
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
from specrq.space import DST, SRC, dropped, load, render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default=DST)
    a = ap.parse_args()
    t = load(a.src)
    md = render(t)
    lost = dropped(t, md)
    if lost:
        print(f"renderer drops {len(lost)} toml value(s) (update specrq/space/render.py):\n  " + "\n  ".join(lost))
        sys.exit(1)
    if a.check:
        cur = open(a.dst).read() if os.path.exists(a.dst) else ""
        if cur != md:
            print(f"{a.dst} is out of date: run python3 tools/space_md.py")
            sys.exit(1)
        print("search_space.md up to date; every toml value rendered")
        return
    open(a.dst, "w").write(md)
    print("wrote", a.dst)


if __name__ == "__main__":
    main()
