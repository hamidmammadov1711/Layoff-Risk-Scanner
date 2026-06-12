import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
!{sys.executable} -m pip install torchmetrics
!{sys.executable} -m pip install optuna
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torchmetrics.classification import MulticlassAccuracy, MulticlassConfusionMatrix
from torchmetrics.utilities.plot import plot_confusion_matrix
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
from imblearn.over_sampling import SMOTE
import optuna

# ----------------------------------------

df = pd.read_csv("06_ai-impact-jobs-layoff-risk-dataset.csv")

# ----------------------------------------

df.info()

# ----------------------------------------

df.describe()

# ----------------------------------------

df.head()

# ----------------------------------------

df.tail()

# ----------------------------------------

df.isnull()

# ----------------------------------------

df.isnull().sum()

# ----------------------------------------

df.dtypes

# ----------------------------------------

df.shape

# ----------------------------------------

df.nunique()

# ----------------------------------------

df.columns

# ----------------------------------------

df['Layoff_Risk'].value_counts()

# ----------------------------------------

print(df.duplicated().sum())

# ----------------------------------------

sns.scatterplot(x=df['Years_of_Experience'], y=df['Tasks_Automated_Percentage'], hue=df['Layoff_Risk'])
plt.show()

# ----------------------------------------

sns.scatterplot(x=df['AI_Usage_Hours_Per_Week'], y=df['Routine_Task_Percentage'], hue=df['Layoff_Risk'])
plt.show()

# ----------------------------------------

sns.scatterplot(x=df['Creativity_Requirement'], y=df['Number_of_AI_Tools_Used'], hue=df['Layoff_Risk'])
plt.show()

# ----------------------------------------

print(df.corr(numeric_only=True))

# ----------------------------------------

sns.scatterplot(data=df, x='Routine_Task_Percentage', y='Creativity_Requirement', hue='Layoff_Risk')
plt.show() # best 

# ----------------------------------------

sns.scatterplot(data=df, x='Routine_Task_Percentage', y='Tasks_Automated_Percentage', hue='Layoff_Risk')
plt.show()

# ----------------------------------------

sns.scatterplot(data=df, x='Number_of_AI_Tools_Used', y='AI_Usage_Hours_Per_Week', hue='Layoff_Risk')
plt.show()

# ----------------------------------------

df.shape

# ----------------------------------------

# 1. Yüksək korrelyasiyalı lazımsız sütunları silirik
df_cleaned = df.drop(columns=['Creativity_Requirement', 'Routine_Task_Percentage'])

# 2. Əgər qalıbsa, təkrarlanan sətirləri təmizləyirik
df_cleaned = df_cleaned.drop_duplicates()

print("Yeni datanın forması (sətir, sütun):", df_cleaned.shape)


# ----------------------------------------

df_cleaned.shape

# ----------------------------------------

# Metn Sütunlarının Rəqəmə Çevrilməsi

# ----------------------------------------

# Mətn sütunlarını silib hədəfi ayırırıq
target = df_cleaned['Layoff_Risk']
features = df_cleaned.drop(columns=['Layoff_Risk'])

# Giriş məlumatlarını (features) 0 və 1-lərə çeviririk
features_encoded = pd.get_dummies(features, drop_first=True)

# Hədəf sütununu sıralı rəqəmlərə çeviririk: Low -> 0, Medium -> 1, High -> 2
target_encoded = target.map({'Low': 0, 'Medium': 1, 'High': 2})

print("Unikal hədəf sinifləri:", target_encoded.unique())



# ----------------------------------------


y_test

# ----------------------------------------

pd.DataFrame(y_test).value_counts()

# ----------------------------------------

pd.DataFrame(y_train).value_counts()

# ----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    features_encoded, target_encoded, test_size=0.2, random_state=43,
    stratify=target_encoded
)
print(f"Öyrənmə dəsti: {X_train.shape} sətir")
print(f"Yoxlama dəsti: {X_test.shape} sətir")


# ----------------------------------------


# --- 1. Tensorların və DataLoader-in yaradılması ---
X_train_numeric = X_train.astype(float)
X_test_numeric = X_test.astype(float)

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train_numeric, y_train)

X_train_t = torch.tensor(X_resampled.values, dtype=torch.float32)
y_train_t = torch.tensor(y_resampled.values, dtype=torch.long)
X_test_t = torch.tensor(X_test_numeric.values, dtype=torch.float32)
y_test_t = torch.tensor(y_test.values, dtype=torch.long)

print("Tensorlar TAM uğurla yaradıldı!")

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

# ----------------------------------------

# --- 2. Model Strukturunun Təyin Edilməsi ---
class LayoffRiskModel(nn.Module):
    def __init__(self, input_dim):  # self və input_dim əlavə edildi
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


# ----------------------------------------

# --- 3. Modelin Başladılması ---
input_size = X_train_numeric.shape[1] 
model = LayoffRiskModel(input_dim=X_train_numeric.shape[1])

print("\nModelin Strukturu:")
print(model)

# ----------------------------------------

class_counts = torch.bincount(y_train_t)
weights = 1.0 / class_counts.float()

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.AdamW(model.parameters(),
                        lr=0.001,
                        weight_decay=1e-4) # Öyrənmə dərəcəsi (Learning Rate)
# Xəta düzəlməyəndə lr-i 10 dəfə azaldacaq
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)


# ƏN VACİB: Ən yaxşı dəqiqliyi izləyən dəyişən mütləq dövrün xaricində olmalıdır!
best_accuracy = 0.0  
epochs = 120
patience = 20
early_stop_counter = 0

print("Təlim başlayır...")
for epoch in range(epochs):
    
    # 2. TƏLİM MƏRHƏLƏSİ
    model.train() # Hər epoch-un başında modeli mütləq TƏLİM rejiminə gətiririk
    epoch_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    # 3. QİYMƏTLƏNDİRMƏ (TEST) MƏRHƏLƏSİ
    model.eval() # Test etməzdən əvvəl modeli QİYMƏTLƏNDİRMƏ rejiminə keçiririk
    with torch.no_grad():
        test_outputs = model(X_test_t)
        _, predictions = torch.max(test_outputs, dim=1)
        correct_preds = (predictions == y_test_t).sum().item()
        accuracy = correct_preds / len(y_test_t)
    
    scheduler.step(accuracy)

    # 4. ƏN YAXŞI MODELİN YADDA SAXLANILMASI MEXANİZMİ
    # Əgər bu epoch-dakı dəqiqlik indiyə qədərki ən yaxşı dəqiqlikdən böyükdürsə:
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        # Yalnız indiyə qədərki ən uğurlu çəkiləri yadda saxlayır
        torch.save(model.state_dict(), 'best_layoff_risk_model.pth')
        print(f"🔥 Yeni ən yaxşı model yadda saxlanıldı! Dəqiqlik: {accuracy * 100:.2f}%")
        early_stop_counter = 0
    else:
        early_stop_counter += 1

    # Hesabatın çap edilməsi (Hər 20 epoch-dan bir)
    if (epoch + 1) % 20 == 0 or epoch == 0:
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(train_loader):.4f} | Cari Test Dəqiqliyi: {accuracy * 100:.2f}%")

    if early_stop_counter >= patience:
        print("⏹ Təlim dayandırıldı (EarlyStopping aktivləşdi).")
        break

print(f"\nTəlim bitdi! Ən yaxşı test dəqiqliyi: {best_accuracy * 100:.2f}% və 'best_layoff_risk_model.pth' olaraq qeyd edildi.")


# ----------------------------------------

#!pip install optuna

# ----------------------------------------

from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import numpy as np

# --- Modeldən ehtimallar ---
model.eval()
with torch.no_grad():
    probs = torch.softmax(model(X_test_t), dim=1).numpy()
    preds = np.argmax(probs, axis=1)
    y_true = y_test_t.numpy()

# --- ROC-AUC hesablanması ---
roc_auc = roc_auc_score(y_true, probs, multi_class="ovr")
print(f"📈 Ümumi ROC-AUC: {roc_auc:.4f}")

# --- ROC əyrisi vizualizasiyası ---
fpr = {}
tpr = {}
for i in range(3):  # 3 sinif: Low, Medium, High
    fpr[i], tpr[i], _ = roc_curve(y_true == i, probs[:, i])
    plt.plot(fpr[i], tpr[i], label=f"Class {i} (Risk)")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves by Class")
plt.legend()
plt.show()


# ----------------------------------------

# 1. İlk növbədə boş model strukturunu eynilə yenidən yaradırıq
# (Ölçü eyni olmalıdır, yəni bayaq çap olunan 46 girişli struktur)
input_size = X_train_numeric.shape[1]
loaded_model = LayoffRiskModel(input_dim=input_size)

# 2. Ən yaxşı nəticə verən .pth çəkilərini bu strukturun içinə yükləyirik
loaded_model.load_state_dict(torch.load('best_layoff_risk_model.pth'))

# 3. Modeli mütləq təxmin (inference/evaluation) rejiminə keçiririk
loaded_model.eval()

print("🎯 Model 'best_layoff_risk_model.pth' faylından uğurla yükləndi və təxminə hazırdır!\n")

# --- NÜMÜNƏ: Test məlumatlarından ilk 5 işçini götürüb riskini təxmin edək ---
with torch.no_grad():
    # Test tensorundan ilk 5 sətiri kəsirik
    yeni_isciler = X_test_t[:11]
    
    # Modelə məlumatı verib xam nəticələri (logits) alırıq
    cixislar = loaded_model(yeni_isciler)
    
    # Ən yüksək ehtimallı sinif indeksini (0, 1 və ya 2) tapırıq
    _, texmin_indeksleri = torch.max(cixislar, dim=1)

# İndeksləri yenidən başa düşəcəyimiz real kateqoriyalara çeviririk
risk_menasi = {0: 'Low', 1: 'Medium', 2: 'High'}
real_texminler = [risk_menasi[idx.item()] for idx in texmin_indeksleri]

# Müqayisə üçün real cavabları da mətndə göstərək
real_cavablar = [risk_menasi[idx.item()] for idx in y_test_t[:11]]

print("🤖 Modelin Təxminləri  :    ", real_texminler)
print("✅ Real Risk Səviyyəsi :   ", real_cavablar)


# ----------------------------------------

import matplotlib.pyplot as plt

# --- Ehtimal paylanması ---
plt.figure(figsize=(8,6))
for i, label in enumerate(["Low", "Medium", "High"]):
    plt.hist(probs[:, i], bins=30, alpha=0.6, label=f"{label} class")

plt.xlabel("Predicted probability")
plt.ylabel("Frequency")
plt.title("Ehtimal paylanması (siniflər üzrə)")
plt.legend()
plt.show()


# ----------------------------------------



# ----------------------------------------

