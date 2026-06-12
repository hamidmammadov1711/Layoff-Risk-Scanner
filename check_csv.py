import pandas as pd
import json

csv_path = r"C:\Users\user\Documents\PythonBootcamp\6_ML_DL\1_DL_Texmin_Etme\06_ai-impact-jobs-layoff-risk-dataset.csv"
df = pd.read_csv(csv_path)

print("Columns:", list(df.columns))
print("Shape:", df.shape)

categorical_cols = ['Education_Level', 'Industry', 'Job_Role', 'Company_Size', 'Job_Level', 'AI_Adoption_Level']
unique_vals = {}
for col in categorical_cols:
    unique_vals[col] = sorted(list(df[col].unique()))
    print(f"{col} unique values:", unique_vals[col])

# Clean the dataset the same way as the notebook
df_cleaned = df.drop(columns=['Creativity_Requirement', 'Routine_Task_Percentage'])
df_cleaned = df_cleaned.drop_duplicates()

target = df_cleaned['Layoff_Risk']
features = df_cleaned.drop(columns=['Layoff_Risk'])

features_encoded = pd.get_dummies(features, drop_first=True)
dummy_columns = list(features_encoded.columns)

print("Number of dummy columns:", len(dummy_columns))
print("Dummy columns in order:")
for i, col in enumerate(dummy_columns):
    print(f"{i}: {col}")
