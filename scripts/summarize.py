"""Print a Markdown table of all finished runs: python scripts/summarize.py [results]"""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
print("| Run | Validation PPL | Test PPL | Parameters | Best step | Train seconds |")
print("| :--- | ---: | ---: | ---: | ---: | ---: |")
for path in sorted(root.glob("*/val_metrics.json")):
    val = json.loads(path.read_text())
    summary = json.loads((path.parent / "summary.json").read_text())
    test_path = path.parent / "test_metrics.json"
    test = f"{json.loads(test_path.read_text())['perplexity']:.4f}" if test_path.exists() else "-"
    print(f"| {path.parent.name} | {val['perplexity']:.4f} | {test} | {val['parameters']:,} "
          f"| {summary['best_step']} | {summary['train_seconds']:.0f} |")
