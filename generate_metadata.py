import pandas as pd
import json
from pathlib import Path

MODEL_DIR = Path("model")
DATASET_PATH = Path(r"C:\Users\user\Documents\PythonBootcamp\6_ML_DL\1_DL_Texmin_Etme\06_ai-impact-jobs-layoff-risk-dataset.csv")

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)
df_cleaned = df.drop(columns=['Creativity_Requirement', 'Routine_Task_Percentage'])
df_cleaned = df_cleaned.drop_duplicates()

categorical_features = ['Education_Level', 'Industry', 'Job_Role', 'Company_Size', 'Job_Level', 'AI_Adoption_Level']
numerical_features = [
    'Age', 'Years_of_Experience', 'Human_Interaction_Level', 
    'Number_of_AI_Tools_Used', 'AI_Usage_Hours_Per_Week', 
    'Tasks_Automated_Percentage', 'AI_Training_Hours'
]

features_metadata = []

# Generate numerical metadata
for col in numerical_features:
    features_metadata.append({
        "name": col,
        "type": "numeric",
        "label": col.replace("_", " ").title(),
        "min": float(df_cleaned[col].min()),
        "max": float(df_cleaned[col].max()),
        "default": round(float(df_cleaned[col].mean()), 1),
        "step": 1.0
    })

# Generate categorical metadata
for col in categorical_features:
    features_metadata.append({
        "name": col,
        "type": "categorical",
        "label": col.replace("_", " ").title(),
        "options": sorted(list(df_cleaned[col].unique())),
        "default": df_cleaned[col].mode()[0]
    })

# Get dummy columns order
features = df_cleaned.drop(columns=['Layoff_Risk'])
features_encoded = pd.get_dummies(features, drop_first=True)
dummy_columns = list(features_encoded.columns)

metadata = {
    "version": "1.0",
    "model_name": "layoff_risk_mlp",
    "input_dim": len(dummy_columns),
    "output_dim": 3,
    "class_labels": ["Low", "Medium", "High"],
    "model_features": dummy_columns,
    "preprocessing": {
        "type": "one_hot_encoding",
        "scaler_path": None,
        "note": "Preprocessed raw features using dynamic one-hot mapping."
    },
    "features": features_metadata
}

with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Generated metadata.json successfully!")
