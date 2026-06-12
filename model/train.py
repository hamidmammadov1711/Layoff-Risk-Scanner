import json
import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Define paths
MODEL_DIR = Path(__file__).parent
PROJECT_ROOT = MODEL_DIR.parent
DATASET_SOURCE = Path(r"C:\Users\user\Documents\PythonBootcamp\6_ML_DL\1_DL_Texmin_Etme\06_ai-impact-jobs-layoff-risk-dataset.csv")
DATASET_DEST = MODEL_DIR / "06_ai-impact-jobs-layoff-risk-dataset.csv"

# 1. Copy dataset if needed
if not DATASET_DEST.exists():
    if DATASET_SOURCE.exists():
        print(f"Copying dataset from {DATASET_SOURCE} to {DATASET_DEST}...")
        shutil.copy(DATASET_SOURCE, DATASET_DEST)
    else:
        print(f"Error: Dataset source not found at {DATASET_SOURCE}")
        # If it doesn't exist, we assume it might be in the current directory or we'll raise an error
        if not Path("06_ai-impact-jobs-layoff-risk-dataset.csv").exists():
            raise FileNotFoundError("Dataset not found anywhere.")
        DATASET_DEST = Path("06_ai-impact-jobs-layoff-risk-dataset.csv")

# 2. Load and Clean Dataset
print("Loading dataset...")
df = pd.read_csv(DATASET_DEST)
df_cleaned = df.drop(columns=['Creativity_Requirement', 'Routine_Task_Percentage'])
df_cleaned = df_cleaned.drop_duplicates()

print(f"Dataset loaded. Cleaned shape: {df_cleaned.shape}")

# Define categorical and numerical features
categorical_features = ['Education_Level', 'Industry', 'Job_Role', 'Company_Size', 'Job_Level', 'AI_Adoption_Level']
numerical_features = [
    'Age', 'Years_of_Experience', 'Human_Interaction_Level', 
    'Number_of_AI_Tools_Used', 'AI_Usage_Hours_Per_Week', 
    'Tasks_Automated_Percentage', 'AI_Training_Hours'
]

# Extract values for metadata.json
features_metadata = []

# Generate numerical metadata
for col in numerical_features:
    min_val = float(df_cleaned[col].min())
    max_val = float(df_cleaned[col].max())
    mean_val = float(df_cleaned[col].mean())
    features_metadata.append({
        "name": col,
        "type": "numeric",
        "label": col.replace("_", " ").title(),
        "min": min_val,
        "max": max_val,
        "default": round(mean_val, 1),
        "step": 1.0
    })

# Generate categorical metadata
for col in categorical_features:
    options = sorted(list(df_cleaned[col].unique()))
    default_val = df_cleaned[col].mode()[0]
    features_metadata.append({
        "name": col,
        "type": "categorical",
        "label": col.replace("_", " ").title(),
        "options": options,
        "default": default_val
    })

# 3. Process Data
target = df_cleaned['Layoff_Risk']
features = df_cleaned.drop(columns=['Layoff_Risk'])

# One-hot encoding
features_encoded = pd.get_dummies(features, drop_first=True)
dummy_columns = list(features_encoded.columns)

target_encoded = target.map({'Low': 0, 'Medium': 1, 'High': 2})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    features_encoded, target_encoded, test_size=0.2, random_state=43,
    stratify=target_encoded
)

# Apply SMOTE
X_train_numeric = X_train.astype(float)
X_test_numeric = X_test.astype(float)

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train_numeric, y_train)

X_train_t = torch.tensor(X_resampled.values, dtype=torch.float32)
y_train_t = torch.tensor(y_resampled.values, dtype=torch.long)
X_test_t = torch.tensor(X_test_numeric.values, dtype=torch.float32)
y_test_t = torch.tensor(y_test.values, dtype=torch.long)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

# 4. Define Model Architecture (exactly matching notebook and production)
class LayoffRiskModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.linear_layer_stack(x)

input_size = X_train_numeric.shape[1]
model = LayoffRiskModel(input_dim=input_size)

# 5. Train Model
class_counts = torch.bincount(y_train_t)
weights = 1.0 / class_counts.float()

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

best_accuracy = 0.0
epochs = 120
patience = 20
early_stop_counter = 0

print("Training model...")
for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_t)
        _, predictions = torch.max(test_outputs, dim=1)
        correct_preds = (predictions == y_test_t).sum().item()
        accuracy = correct_preds / len(y_test_t)
    
    scheduler.step(accuracy)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(model.state_dict(), MODEL_DIR / 'best_layoff_risk_model.pth')
        print(f"Epoch {epoch+1:02d} | New best accuracy: {accuracy * 100:.2f}%")
        early_stop_counter = 0
    else:
        early_stop_counter += 1

    if early_stop_counter >= patience:
        print(f"Early stopping at epoch {epoch+1}")
        break

print(f"Training completed! Best Accuracy: {best_accuracy * 100:.2f}%")

# 6. Save metadata.json
metadata = {
    "version": "1.0",
    "model_name": "layoff_risk_mlp",
    "input_dim": input_size,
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

metadata_path = MODEL_DIR / "metadata.json"
with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print(f"Successfully generated metadata at {metadata_path}")
