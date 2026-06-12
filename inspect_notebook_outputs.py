import json
from pathlib import Path

notebook_path = Path("model/06_ai-impact-jobs-layoff-risk-calculate-model.ipynb")
with notebook_path.open("r", encoding="utf-8") as f:
    notebook = json.load(f)

keywords = ["info()", "describe()", "columns", "head()", "nunique()", "dtypes", "shape", "value_counts()"]

for i, cell in enumerate(notebook.get("cells", [])):
    if cell.get("cell_type") == "code":
        source = "".join(cell.get("source", []))
        if any(kw in source for kw in keywords):
            print(f"Cell {i} source:\n{source}\n")
            print("Outputs:")
            for output in cell.get("outputs", []):
                if output.get("output_type") == "stream":
                    print("".join(output.get("text", [])))
                elif "data" in output:
                    if "text/plain" in output["data"]:
                        print("".join(output["data"]["text/plain"]))
                    if "text/html" in output["data"]:
                        # Just print first 200 chars of HTML
                        print("".join(output["data"]["text/html"])[:200] + "...")
            print("="*80)
