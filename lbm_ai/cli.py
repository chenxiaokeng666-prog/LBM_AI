import argparse
import dataclasses
import os
import sys
import types
import typing

from .cases import CASES
from .runner import run_case


def _prog_name():
    """Program name for argparse, derived from how the CLI was invoked:
    the argv[0] basename (run.py via the wrapper, lbm-run via the console
    script), or "python -m lbm_ai.cli" for a module-style invocation."""
    base = os.path.basename(sys.argv[0])
    if base in ("cli.py", "__main__.py"):  # python -m lbm_ai.cli runs cli.py as argv[0]
        return "python -m lbm_ai.cli"
    return base


def _coerce(hint, raw):
    """Convert a --set string to the annotated type (bool/int/float/str/None/Optional)."""
    origin = typing.get_origin(hint)
    if origin is typing.Union or (hasattr(types, "UnionType") and origin is types.UnionType):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        if raw.lower() in ("none", "null"):
            return None
        return _coerce(args[0], raw) if args else raw
    if hint is bool:
        return raw.lower() in ("1", "true", "yes", "on")
    if hint is int:
        return int(raw)
    if hint is float:
        return float(raw)
    return raw  # str and anything else


def _list_cases():
    """Print every registered case (sorted) with its Config fields, type
    annotations and default values (the same fields --set accepts)."""
    for name in sorted(CASES):
        cfg = CASES[name].Config
        hints = typing.get_type_hints(cfg)
        print(name)
        for f in dataclasses.fields(cfg):
            hint = hints.get(f.name, f.type)
            default = "<required>" if f.default is dataclasses.MISSING else repr(f.default)
            print(f"  {f.name}: {getattr(hint, '__name__', hint)} = {default}")


def main():
    p = argparse.ArgumentParser(prog=_prog_name())
    p.add_argument("case", nargs="?", choices=sorted(CASES))
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.list:
        _list_cases()
        return
    if args.case is None:
        p.error("no case given; pass a case name or --list")
    case = CASES[args.case]
    hints = typing.get_type_hints(case.Config)
    fields = {f.name: f for f in dataclasses.fields(case.Config)}
    overrides = {}
    for item in args.overrides:
        key, sep, value = item.partition("=")
        if not sep:
            p.error(f"invalid --set {item!r}: expected KEY=VALUE")
        if key not in fields:
            p.error(f"unknown option '{key}' for case '{args.case}'. Valid: {', '.join(fields)}")
        if key == "plot":
            p.error("use the --plot flag instead of --set plot=...")
        try:
            overrides[key] = _coerce(hints.get(key, str), value)
        except ValueError:
            p.error(f"invalid value {value!r} for option '{key}' of case '{args.case}'")
    cfg = case.Config(**overrides, plot=args.plot)
    run_case(case, cfg)


if __name__ == "__main__":
    main()
