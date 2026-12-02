"""
Rebuild SB3-style console tables from a tensorboard event file/dir.

CLI:     python Utils/tb_dump.py <run dir or event file> [> log.txt]
Import:  from Utils.tb_dump import format_tb_tables

Note: SB3 excludes time/episodes, time/time_elapsed and train/n_updates
from tensorboard, so those keys cannot be recovered.
"""
import sys
from collections import defaultdict

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def format_tb_tables(path: str) -> list[str]:
    """Return one formatted table (multi-line string) per logged step."""
    ea = EventAccumulator(path, size_guidance={"scalars": 0})  # 0 = keep all
    ea.Reload()

    by_step = defaultdict(dict)
    for tag in ea.Tags()["scalars"]:
        for e in ea.Scalars(tag):
            by_step[e.step][tag] = e.value

    tables = []
    for step in sorted(by_step):
        groups = defaultdict(dict)
        for tag, v in by_step[step].items():
            g, _, k = tag.partition("/")
            groups[g][k] = v
        groups.setdefault("time", {})["total_timesteps"] = step

        rows = []
        for g in sorted(groups):
            rows.append((f"{g}/", ""))
            for k in sorted(groups[g]):
                v = groups[g][k]
                rows.append((f"   {k}", f"{v:.3g}" if isinstance(v, float) else str(v)))

        kw = max(len(r[0]) for r in rows)
        vw = max(len(r[1]) for r in rows)
        line = "-" * (kw + vw + 7)
        body = [f"| {k:<{kw}} | {v:<{vw}} |" for k, v in rows]
        tables.append("\n".join([line, *body, line]))
    return tables


if __name__ == "__main__":
    print("\n".join(format_tb_tables(sys.argv[1])))
