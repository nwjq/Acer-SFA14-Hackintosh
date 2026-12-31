#!/usr/bin/env python3
"""Writable debug switches are for root. These are written by scripts or tools that run as the user."""
import re
import sys
from pathlib import Path

BY_USER = {
    "x1e_brightness", "x1e_power_mode", "x1e_gpu_slumber", "x1e_ddr_bw_floor",  # measuring scripts
    "x1e_ftrace_enable", "x1e_ftrace_publish",  # tools/frame-pacing/collect-macos.sh and frame scripts
    "x1e_camera_stream", "x1e_camera_live",  # tools/stage5-camera viewer and x1e-camsnap
}

here = Path(__file__).resolve().parent
found, wrong = set(), []
for path in sorted(here.glob("native-*/*")):
    if path.suffix not in (".cpp", ".h", ".c"):
        continue
    for m in re.finditer(r"\bSYSCTL_\w+\(_debug,\s*OID_AUTO,\s*(\w+),([^;]*?)CTLFLAG_LOCKED", path.read_text()):
        name, flags = m[1], m[2]
        if "CTLFLAG_ANYBODY" in flags and re.search(r"CTLFLAG_(RW|WR)\b", flags):
            found.add(name)
            if name not in BY_USER:
                wrong.append(f"{path.relative_to(here)}: debug.{name} can be written by any user")
wrong += [f"debug.{name} is on the list but not writable by any user" for name in sorted(BY_USER - found)]
if wrong:
    sys.exit("\n".join(wrong))
print("test_sysctl_access: ALL PASSED")
