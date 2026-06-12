import json
import sys
from pathlib import Path

notebook_path = Path("model/06_ai-impact-jobs-layoff-risk-calculate-model.ipynb")
output_path = Path("notebook_dump.txt")

with notebook_path.open("r", encoding="utf-8") as f:
    notebook = json.load(f)

with output_path.open("w", encoding="utf-8") as out:
    for i, cell in enumerate(notebook.get("cells", [])):
        cell_type = cell.get("cell_type")
        out.write(f"=== CELL {i} ({cell_type}) ===\n")
        
        # Write source
        source = cell.get("source", [])
        if isinstance(source, list):
            source_text = "".join(source)
        else:
            source_text = str(source)
        out.write(f"--- SOURCE ---\n{source_text}\n")
        
        # Write outputs
        outputs = cell.get("outputs", [])
        if outputs:
            out.write("--- OUTPUTS ---\n")
            for output in outputs:
                out_type = output.get("output_type")
                if out_type == "stream":
                    out.write("".join(output.get("text", [])))
                elif "data" in output:
                    if "text/plain" in output["data"]:
                        out.write("".join(output["data"]["text/plain"]))
                    if "text/html" in output["data"]:
                        out.write("[HTML Output]\n")
        out.write("\n" + "="*80 + "\n\n")

print("Dumped notebook to notebook_dump.txt")
