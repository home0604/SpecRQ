"""E11 search space (framework): load + validate configs/search_space.toml, render configs/search_space.md.

API:  load(path=SRC) -> dict (validated);  validate(t);  render(t) -> str;  dropped(t, md) -> [toml paths not in md];
      check(path_md=DST) -> bool (md up to date and nothing dropped)
CLI:  python3 tools/space_md.py [--check]   (thin wrapper around this package)
"""
from .loader import DST, ORDER, REPO, SRC, dropped, load, validate  # noqa: F401
from .render import render  # noqa: F401


def check(src=SRC, dst=DST):
    """True if dst equals the rendering of src and the rendering drops no toml value."""
    import os
    t = load(src)
    md = render(t)
    cur = open(dst).read() if os.path.exists(dst) else ""
    return cur == md and not dropped(t, md)
