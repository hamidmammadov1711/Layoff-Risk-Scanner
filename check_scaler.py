import json
import sys
from pathlib import Path

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding="utf-8")

notebook_path = Path("model/06_ai-impact-jobs-layoff-risk-calculate-model.ipynb")
with notebook_path.open("r", encoding="utf-8") as f:
    notebook = json.load(f)

for i, cell in enumerate(notebook.get("cells", [])):
    if cell.get("cell_type") == "code":
        source = "".join(cell.get("source", []))
        if any(w in source.lower() for w in ["scale", "scaler", "standardscaler"]):
            print(f"Cell {i} source:\n{source}\n")
            print("="*80)
