"""Run the full analysis pipeline end-to-end.

Usage
-----
    python main.py                 # all stages
    python main.py --stages eda stats clustering
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import classification          # noqa: E402
import clustering              # noqa: E402
import deep_learning           # noqa: E402
import eda                     # noqa: E402
import interpretability        # noqa: E402
import model_comparison        # noqa: E402
import pipeline_diagram        # noqa: E402
import rashomon                # noqa: E402
import statistical_analysis    # noqa: E402

STAGES = {
    "eda": eda.run,                          # RQ1  descriptive analysis & visualisation
    "stats": statistical_analysis.run,       # RQ1-2 regression, sex differences, mediation
    "clustering": clustering.run,            # RQ3  lifestyle phenotypes & symptom subtypes
    "classification": classification.run,    # RQ4  classical ML + ablation
    "deep": deep_learning.run,               # RQ4  MLP & multi-task MLP deep ensembles
    "interpret": interpretability.run,       # RQ4  SHAP, permutation importance, PDP
    "compare": model_comparison.run,         # RQ4  DeLong tests & decision curves
    "diagram": pipeline_diagram.run,         # Figure 1 pipeline overview
    "rashomon": rashomon.run,                # conference paper: Rashomon-set analysis (~20 min)
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    args = parser.parse_args()
    t0 = time.time()
    for name in args.stages:
        start = time.time()
        STAGES[name]()
        print(f"  -> {name} finished in {time.time() - start:.0f}s\n")
    print(f"Pipeline complete in {time.time() - t0:.0f}s. Outputs in results/.")


if __name__ == "__main__":
    main()
