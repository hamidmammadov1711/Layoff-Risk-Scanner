import json
from pathlib import Path

notebook_path = Path("model/06_ai-impact-jobs-layoff-risk-calculate-model.ipynb")
with notebook_path.open("r", encoding="utf-8") as f:
    notebook = json.load(f)

for i, cell in enumerate(notebook.get("cells", [])):
    if cell.get("cell_type") == "code":
        source = "".join(cell.get("source", []))
        if "read_csv" in source or "download" in source or "wget" in source or "curl" in source:
            print(f"Cell {i} source:\n{source}\n")
            print("Outputs:")
            for output in cell.get("outputs", []):
                if output.get("output_type") == "stream":
                    print("".join(output.get("text", [])))
                elif "data" in output and "text/plain" in output["data"]:
                    print("".join(output["data"]["text/plain"]))
            print("="*80)
