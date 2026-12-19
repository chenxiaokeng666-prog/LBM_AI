from dataclasses import dataclass
from typing import Any, Callable, Protocol


@dataclass
class CaseConfig:
    """Shared run-control fields every case Config inherits."""
    steps: int
    log_every: int
    outdir: str
    plot: bool = False

    def __post_init__(self):
        if not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError(f"steps must be a positive integer, got {self.steps!r}")
        if not isinstance(self.log_every, int) or self.log_every < 1:
            raise ValueError(f"log_every must be a positive integer, got {self.log_every!r}")
        if not isinstance(self.outdir, str) or not self.outdir:
            raise ValueError(f"outdir must be a non-empty string, got {self.outdir!r}")


class Case(Protocol):
    """The structural contract of a case module (until now only duck-typed):
    `Config` (a CaseConfig subclass), `build(cfg) -> Simulation` and
    `diagnostics(sim) -> dict` are required; `snapshot(sim)`,
    `finalize(sim, history, snapshots, cfg, outdir)` and the module flag
    `OPEN_BOUNDARY` are optional. `run_case` checks the required trio up front
    via validate_case()."""
    Config: type
    build: Callable[[CaseConfig], Any]
    diagnostics: Callable[[Any], dict]


def validate_case(case):
    """Early contract check for run_case: raise TypeError naming what a case module
    is missing. Required: Config, build, diagnostics; optional: snapshot, finalize,
    OPEN_BOUNDARY."""
    missing = [name for name in ("Config", "build", "diagnostics") if not hasattr(case, name)]
    if missing:
        name = getattr(case, "__name__", repr(case))
        raise TypeError(
            f"case {name!r} is missing the required attribute(s): {', '.join(missing)}; "
            "a case module provides Config, build(cfg), diagnostics(sim), and "
            "optionally snapshot(sim) and finalize(sim, history, snapshots, cfg, outdir)")
