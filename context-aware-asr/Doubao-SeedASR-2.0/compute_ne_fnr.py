#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute NE-FNR on ContextASR-Speech_Mandarin (official ContextASR-Bench caliber).

Thin entry point: forwards all arguments to kit/run_official_metrics.py with
--metric ne_fnr fixed. Example:

  python compute_ne_fnr.py --pred results/ctxless/predictions.jsonl \
      --bench_root ContextASR-Speech_Mandarin.jsonl [--tag my_model]

See kit/run_official_metrics.py for the pipeline and the --no-normalize flag.
"""

import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "kit" / "run_official_metrics.py"
sys.exit(subprocess.call([sys.executable, str(KIT), "--metric", "ne_fnr"] + sys.argv[1:]))
