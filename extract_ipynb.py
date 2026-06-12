import json
from pathlib import Path

notebook_path = Path("model/06_ai-impact-jobs-layoff-risk-calculate-model.ipynb")
output_path = Path("extracted_code.py")

if not notebook_path.exists():
    print(f"Error: {notebook_path} does not exist")
    exit(1)

with notebook_path.open("r", encoding="utf-8") as f:
    notebook = json.load(f)

code_lines = []
for cell in notebook.get("cells", []):
    if cell.get("cell_type") == "code":
        source = cell.get("source", [])
        if isinstance(source, list):
            code_lines.extend(source)
            code_lines.append("\n\n# " + "-"*40 + "\n\n")
        elif isinstance(source, str):
            code_lines.append(source)
            code_lines.append("\n\n# " + "-"*40 + "\n\n")

output_path.write_text("".join(code_lines), encoding="utf-8")
print(f"Successfully extracted code to {output_path}")
