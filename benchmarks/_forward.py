"""Shared by the benchmarks/ wrappers: run an existing driver with argv unchanged (os.execv, same interpreter, same
environment), after printing a short header on --help. The driver's own --help text follows unchanged."""
from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def forward(driver, argv, header, pre=()):
    """driver: path relative to the repo root; pre: fixed leading arguments (e.g. bmu_tau's 'lb_tau.py')"""
    path = os.path.join(REPO, driver)
    if any(a in ("-h", "--help") for a in argv):
        print(f"[{os.path.basename(sys.argv[0])}] {header}\n[forwards to {driver}{' ' + ' '.join(pre) if pre else ''}; "
              f"its help follows]\n", flush=True)
    flags = sys.orig_argv[1:sys.orig_argv.index(sys.argv[0])] if sys.argv[0] in sys.orig_argv else []  # e.g. torchrun's -u
    os.execv(sys.executable, [sys.executable, *flags, path, *pre, *argv])


def subcommands(name, table, argv, header):
    """'<wrapper> <step> args..' -> table[step] = (driver, pre, one-line description)"""
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in table:
        print(f"usage: {name} <step> [driver args ..]\n{header}\nsteps:")
        for k, (drv, pre, desc) in table.items():
            print(f"  {k:<10} {drv}{' ' + ' '.join(pre) if pre else ''}: {desc}")
        sys.exit(0 if not argv or argv[0] in ("-h", "--help") else 2)
    drv, pre, desc = table[argv[0]]
    forward(drv, argv[1:], f"{argv[0]}: {desc}", pre)
