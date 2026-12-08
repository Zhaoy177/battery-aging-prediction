# -*- coding: utf-8 -*-
"""
Compatibility entrypoint.

Run the maintained agent implementation from:
`battery_aging_agent_workspace/agent.py`
"""

from __future__ import annotations

import runpy
from pathlib import Path


if __name__ == "__main__":
    workspace_agent = Path(__file__).resolve().parent / "battery_aging_agent_workspace" / "agent.py"
    runpy.run_path(str(workspace_agent), run_name="__main__")
