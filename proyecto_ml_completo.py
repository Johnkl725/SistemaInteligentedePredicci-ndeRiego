"""
================================================================================
PROYECTO DE MINERÍA DE DATOS - METODOLOGÍA CRISP-DM
Dataset: Predicción de Resultados de Cultivos
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Librerías de Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, precision_recall_curve, average_precision_score)

# Modelos de Machine Learning
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               AdaBoostClassifier, ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# SMOTE para balanceo de clases
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Para guardar modelos
import joblib
import pickle
from datetime import datetime

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("FASE 1: COMPRENSIÓN DEL NEGOCIO (Business Understanding)")
print("="*80)
print("""
OBJETIVO: Predecir el resultado (éxito/fracaso) de cultivos basándose en:
- Tipo de cultivo (crop ID)
- Tipo de suelo (soil_type)
- Etapa de plántula (Seedling Stage)
- MOI (Índice de humedad del suelo)
- Temperatura
- Humedad ambiental

PROBLEMA: Clasificación binaria (result: 0 = fracaso, 1 = éxito)
""")

print("\n" + "="*80)
print("FASE 2: COMPRENSIÓN DE LOS DATOS (Data Understanding)")
print("="*80)

df = pd.read_excel('C:/Users/Usuario/Downloads/Agricultura/dataSalvadora.xlsx')


print(f"\n📊 Dimensiones del dataset: {df.shape[0]} filas x {df.shape[1]} columnas")
print(f"\n📋 Columnas: {df.columns.tolist()}")
print(f"\n🔍 Tipos de datos:\n{df.dtypes}")
print(f"\n📈 Primeras filas del dataset:")
print(df.head(10))

# Información estadística
print("\n" + "="*80)
print("ESTADÍSTICAS DESCRIPTIVAS")
print("="*80)
print(df.describe())

# Valores únicos en variables categóricas
print("\n📌 Valores únicos en variables categóricas:")
for col in ['crop ID', 'soil_type', 'Seedling Stage']:
    print(f"\n{col}: {df[col].nunique()} valores únicos")
    print(df[col].value_counts())

# Distribución de la variable objetivo
print("\n🎯 Distribución de la variable objetivo (result):")
print(df['result'].value_counts())
print(f"\nProporción:")
print(df['result'].value_counts(normalize=True))

# Valores nulos
print("\n❓ Valores nulos por columna:")
print(df.isnull().sum())

print("\n" + "="*80)
print("FASE 3: PREPARACIÓN DE LOS DATOS (Data Preparation)")
print("="*80)

# Copiar dataset original
df_original = df.copy()

# 3.1 Limpieza de datos
print("\n🧹 Paso 3.1: Limpieza de datos")

# Detectar y manejar outliers en humidity (valor máximo 775 es anómalo)
print(f"\nOutliers detectados en humidity: {len(df[df['humidity'] > 200])} registros")
print(f"Rango actual de humidity: [{df['humidity'].min()}, {df['humidity'].max()}]")

# Limitar humidity a valores razonables (0-100%)
df['humidity_cleaned'] = df['humidity'].clip(upper=100)
print(f"Rango corregido de humidity: [{df['humidity_cleaned'].min()}, {df['humidity_cleaned'].max()}]")

# 3.2 Codificación de variables categóricas
print("\n🔤 Paso 3.2: Codificación de variables categóricas")

# Label Encoding para variables categóricas
le_crop = LabelEncoder()
le_soil = LabelEncoder()
le_seedling = LabelEncoder()

df['crop_encoded'] = le_crop.fit_transform(df['crop ID'])
df['soil_encoded'] = le_soil.fit_transform(df['soil_type'])
df['seedling_encoded'] = le_seedling.fit_transform(df['Seedling Stage'])

print(f"\nCrop ID mapeado: {dict(zip(le_crop.classes_, le_crop.transform(le_crop.classes_)))}")
print(f"Soil Type mapeado: {dict(zip(le_soil.classes_, le_soil.transform(le_soil.classes_)))}")
print(f"Seedling Stage mapeado: {dict(zip(le_seedling.classes_, le_seedling.transform(le_seedling.classes_)))}")

# 3.3 Ingeniería de características
print("\n⚙️ Paso 3.3: Ingeniería de características")

df['temp_humidity_ratio'] = df['temp'] / (df['humidity_cleaned'] + 1)
df['moi_temp_interaction'] = df['MOI'] * df['temp']
df['temp_squared'] = df['temp'] ** 2
df['humidity_squared'] = df['humidity_cleaned'] ** 2
df['moi_squared'] = df['MOI'] ** 2

print("Nuevas características creadas:")
print("- temp_humidity_ratio: Relación temperatura/humedad")
print("- moi_temp_interaction: Interacción MOI x temperatura")
print("- temp_squared, humidity_squared, moi_squared: Términos cuadráticos")

# Seleccionar características finales
feature_cols = ['crop_encoded', 'soil_encoded', 'seedling_encoded', 'MOI', 
                'temp', 'humidity_cleaned', 'temp_humidity_ratio', 
                'moi_temp_interaction', 'temp_squared', 'humidity_squared', 'moi_squared']

X = df[feature_cols]
y = df['result']

print(f"\n✅ Dataset preparado con {X.shape[1]} características")

print("\n" + "="*80)
print("EXPLORACIÓN VISUAL DE DATOS (EDA)")
print("="*80)

# Crear directorio para gráficos
import os
os.makedirs('/home/claude/visualizaciones', exist_ok=True)

# 1. Matriz de correlación
plt.figure(figsize=(14, 10))
correlation_matrix = df[['MOI', 'temp', 'humidity_cleaned', 'result', 
                         'temp_humidity_ratio', 'moi_temp_interaction']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Matriz de Correlación', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/visualizaciones/01_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Gráfico 1: Matriz de correlación guardado")

# 2. Distribución de la variable objetivo
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df['result'].value_counts().plot(kind='bar', ax=axes[0], color=['#e74c3c', '#2ecc71'])
axes[0].set_title('Distribución de Result (Conteo)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Result')
axes[0].set_ylabel('Frecuencia')
axes[0].set_xticklabels(['Fracaso (0)', 'Éxito (1)'], rotation=0)

df['result'].value_counts(normalize=True).plot(kind='pie', ax=axes[1], 
                                                autopct='%1.1f%%', 
                                                colors=['#e74c3c', '#2ecc71'])
axes[1].set_title('Proporción de Result', fontsize=14, fontweight='bold')
axes[1].set_ylabel('')
plt.tight_layout()
plt.savefig('/home/claude/visualizaciones/02_target_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Gráfico 2: Distribución de variable objetivo guardado")

# 3. Boxplots de variables numéricas por resultado
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
numeric_cols = ['MOI', 'temp', 'humidity_cleaned']
for idx, col in enumerate(numeric_cols):
    row, col_idx = idx // 3, idx % 3
    df.boxplot(column=col, by='result', ax=axes[row, col_idx])
    axes[row, col_idx].set_title(f'{col} por Result')
    axes[row, col_idx].set_xlabel('Result (0=Fracaso, 1=Éxito)')
    axes[row, col_idx].set_ylabel(col)

# Gráficos adicionales
for idx, col in enumerate(['temp_humidity_ratio', 'moi_temp_interaction', 'temp_squared']):
    row, col_idx = (idx + 3) // 3, (idx + 3) % 3
    df.boxplot(column=col, by='result', ax=axes[row, col_idx])
    axes[row, col_idx].set_title(f'{col} por Result')
    axes[row, col_idx].set_xlabel('Result (0=Fracaso, 1=Éxito)')
    axes[row, col_idx].set_ylabel(col)

plt.suptitle('Comparación de Variables Numéricas por Resultado', 
             fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('/home/claude/visualizaciones/03_boxplots.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Gráfico 3: Boxplots guardados")

# 4. Distribuciones de variables categóricas
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
categorical_cols = ['crop ID', 'soil_type', 'Seedling Stage']
for idx, col in enumerate(categorical_cols):
    pd.crosstab(df[col], df['result'], normalize='index').plot(
        kind='bar', stacked=False, ax=axes[idx], color=['#e74c3c', '#2ecc71'])
    axes[idx].set_title(f'Result por {col}', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel('Proporción')
    axes[idx].legend(['Fracaso (0)', 'Éxito (1)'])
    axes[idx].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('/home/claude/visualizaciones/04_categorical_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Gráfico 4: Distribuciones categóricas guardadas")

# 5. Pairplot de variables principales
sample_df = df[['MOI', 'temp', 'humidity_cleaned', 'result']].sample(min(2000, len(df)))
pairplot = sns.pairplot(sample_df, hue='result', palette={0: '#e74c3c', 1: '#2ecc71'}, 
                        diag_kind='kde', height=3)
pairplot.fig.suptitle('Pairplot de Variables Principales', y=1.02, fontsize=16, fontweight='bold')
plt.savefig('/home/claude/visualizaciones/05_pairplot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Gráfico 5: Pairplot guardado")

print("\n" + "="*80)
print("FASE 4: MODELADO (Modeling)")
print("="*80)

# División del dataset
print("\n📊 División del dataset:")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      random_state=42, stratify=y)
print(f"Train set: {X_train.shape[0]} muestras")
print(f"Test set: {X_test.shape[0]} muestras")
print(f"Proporción train: {y_train.value_counts(normalize=True).to_dict()}")
print(f"Proporción test: {y_test.value_counts(normalize=True).to_dict()}")

# Escalado de características
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Verificar si se necesita SMOTE
print(f"\n⚖️ Análisis de balance de clases:")
class_distribution = y_train.value_counts()
minority_class = class_distribution.min()
majority_class = class_distribution.max()
imbalance_ratio = majority_class / minority_class

print(f"Clase mayoritaria: {majority_class} muestras")
print(f"Clase minoritaria: {minority_class} muestras")
print(f"Ratio de desbalance: {imbalance_ratio:.2f}")

# Aplicar SMOTE si hay desbalance significativo (ratio > 1.5)
use_smote = imbalance_ratio > 1.5

if use_smote:
    print("\n🔄 Aplicando SMOTE para balancear las clases...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    print(f"Dataset después de SMOTE: {X_train_resampled.shape[0]} muestras")
    print(f"Nueva distribución: {pd.Series(y_train_resampled).value_counts().to_dict()}")
else:
    print("\n✓ No se requiere SMOTE (clases balanceadas)")
    X_train_resampled = X_train_scaled
    y_train_resampled = y_train

print("\n" + "="*80)
print("ENTRENAMIENTO DE MÚLTIPLES MODELOS")
print("="*80)

# Diccionario de modelos
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(n_estimators=100, random_state=42, verbose=-1),
    'SVM': SVC(probability=True, random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
    'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42)
}

# Almacenar resultados
results = []
trained_models = {}

print("\n🚀 Entrenando y evaluando modelos...\n")

for name, model in models.items():
    print(f"{'='*60}")
    print(f"Modelo: {name}")
    print(f"{'='*60}")
    
    # Entrenar modelo
    model.fit(X_train_resampled, y_train_resampled)
    
    # Predicciones
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    if y_pred_proba is not None:
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        avg_precision = average_precision_score(y_test, y_pred_proba)
    else:
        roc_auc = np.nan
        avg_precision = np.nan
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_resampled, y_train_resampled, 
                                cv=5, scoring='accuracy')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}" if not np.isnan(roc_auc) else "ROC-AUC: N/A")
    print(f"Avg Precision: {avg_precision:.4f}" if not np.isnan(avg_precision) else "Avg Precision: N/A")
    print(f"CV Accuracy: {cv_mean:.4f} (+/- {cv_std:.4f})")
    print()
    
    # Guardar resultados
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc,
        'Avg_Precision': avg_precision,
        'CV_Mean': cv_mean,
        'CV_Std': cv_std
    })
    
    # Guardar modelo entrenado
    trained_models[name] = {
        'model': model,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

print("\n" + "="*80)
print("FASE 5: EVALUACIÓN (Evaluation)")
print("="*80)

# Crear DataFrame de resultados
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('F1-Score', ascending=False)

print("\n📊 TABLA DE COMPARACIÓN DE MODELOS")
print("="*80)
print(results_df.to_string(index=False))

# Identificar el mejor modelo
best_model_name = results_df.iloc[0]['Model']
best_model_f1 = results_df.iloc[0]['F1-Score']

print(f"\n🏆 MEJOR MODELO: {best_model_name} (F1-Score: {best_model_f1:.4f})")

# Visualización de comparación de modelos
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Gráfico 1: Accuracy
results_df.plot(x='Model', y='Accuracy', kind='barh', ax=axes[0, 0], 
                color='steelblue', legend=False)
axes[0, 0].set_title('Accuracy por Modelo', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Accuracy')
axes[0, 0].set_xlim([0, 1])

# Gráfico 2: F1-Score
results_df.plot(x='Model', y='F1-Score', kind='barh', ax=axes[0, 1], 
                color='coral', legend=False)
axes[0, 1].set_title('F1-Score por Modelo', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('F1-Score')
axes[0, 1].set_xlim([0, 1])

# Gráfico 3: ROC-AUC
valid_roc = results_df[results_df['ROC-AUC'].notna()]
if len(valid_roc) > 0:
    valid_roc.plot(x='Model', y='ROC-AUC', kind='barh', ax=axes[1, 0], 
                   color='lightgreen', legend=False)
    axes[1, 0].set_title('ROC-AUC por Modelo', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('ROC-AUC')
    axes[1, 0].set_xlim([0, 1])

# Gráfico 4: Comparación de múltiples métricas
metrics_to_plot = results_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score']].set_index('Model')
metrics_to_plot.plot(kind='barh', ax=axes[1, 1], width=0.8)
axes[1, 1].set_title('Comparación de Métricas', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Score')
axes[1, 1].legend(loc='lower right')
axes[1, 1].set_xlim([0, 1])

plt.tight_layout()
plt.savefig('/home/claude/visualizaciones/06_model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n✓ Gráfico 6: Comparación de modelos guardado")

# Análisis detallado del mejor modelo
print(f"\n{'='*80}")
print(f"ANÁLISIS DETALLADO DEL MEJOR MODELO: {best_model_name}")
print(f"{'='*80}")

best_model_data = trained_models[best_model_name]
best_model = best_model_data['model']
best_predictions = best_model_data['predictions']
best_probabilities = best_model_data['probabilities']

# Reporte de clasificación
print("\n📋 Classification Report:")
print(classification_report(y_test, best_predictions, target_names=['Fracaso (0)', 'Éxito (1)']))

# Matriz de confusión
cm = confusion_matrix(y_test, best_predictions)
print("\n📊 Matriz de Confusión:")
print(cm)

# Visualización de matriz de confusión
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], 
            xticklabels=['Fracaso (0)', 'Éxito (1)'],
            yticklabels=['Fracaso (0)', 'Éxito (1)'])
axes[0].set_title(f'Matriz de Confusión - {best_model_name}', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Verdadero')
axes[0].set_xlabel('Predicho')

# Matriz de confusión normalizada
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Greens', ax=axes[1],
            xticklabels=['Fracaso (0)', 'Éxito (1)'],
            yticklabels=['Fracaso (0)', 'Éxito (1)'])
axes[1].set_title(f'Matriz de Confusión Normalizada - {best_model_name}', 
                  fontsize=14, fontweight='bold')
axes[1].set_ylabel('Verdadero')
axes[1].set_xlabel('Predicho')

plt.tight_layout()
plt.savefig('/home/claude/visualizaciones/07_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n✓ Gráfico 7: Matriz de confusión guardado")

# Curvas ROC y Precision-Recall
if best_probabilities is not None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Curva ROC
    fpr, tpr, _ = roc_curve(y_test, best_probabilities)
    roc_auc = roc_auc_score(y_test, best_probabilities)
    
    axes[0].plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC curve (AUC = {roc_auc:.4f})')
    axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    axes[0].set_xlim([0.0, 1.0])
    axes[0].set_ylim([0.0, 1.05])
    axes[0].set_xlabel('False Positive Rate', fontsize=12)
    axes[0].set_ylabel('True Positive Rate', fontsize=12)
    axes[0].set_title(f'Curva ROC - {best_model_name}', fontsize=14, fontweight='bold')
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)
    
    # Curva Precision-Recall
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, best_probabilities)
    avg_precision = average_precision_score(y_test, best_probabilities)
    
    axes[1].plot(recall_curve, precision_curve, color='green', lw=2,
                 label=f'PR curve (AP = {avg_precision:.4f})')
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel('Recall', fontsize=12)
    axes[1].set_ylabel('Precision', fontsize=12)
    axes[1].set_title(f'Curva Precision-Recall - {best_model_name}', 
                     fontsize=14, fontweight='bold')
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/claude/visualizaciones/08_roc_pr_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Gráfico 8: Curvas ROC y Precision-Recall guardadas")

# Feature Importance (si el modelo lo soporta)
if hasattr(best_model, 'feature_importances_'):
    print(f"\n📊 Feature Importance - {best_model_name}:")
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(feature_importance.to_string(index=False))
    
    # Visualización
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['Feature'], feature_importance['Importance'], color='teal')
    plt.xlabel('Importancia', fontsize=12)
    plt.ylabel('Característica', fontsize=12)
    plt.title(f'Importancia de Características - {best_model_name}', 
              fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('/home/claude/visualizaciones/09_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Gráfico 9: Feature Importance guardado")

print("\n" + "="*80)
print("FASE 6: DESPLIEGUE (Deployment)")
print("="*80)

# Crear directorio para modelos
os.makedirs('/home/claude/modelos_guardados', exist_ok=True)

# Guardar el mejor modelo
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_filename = f'/home/claude/modelos_guardados/best_model_{best_model_name.replace(" ", "_")}_{timestamp}.pkl'

# Guardar modelo, scaler y encoders
model_package = {
    'model': best_model,
    'scaler': scaler,
    'label_encoders': {
        'crop': le_crop,
        'soil': le_soil,
        'seedling': le_seedling
    },
    'feature_names': feature_cols,
    'model_name': best_model_name,
    'metrics': {
        'accuracy': results_df.iloc[0]['Accuracy'],
        'f1_score': results_df.iloc[0]['F1-Score'],
        'precision': results_df.iloc[0]['Precision'],
        'recall': results_df.iloc[0]['Recall']
    },
    'timestamp': timestamp
}

with open(model_filename, 'wb') as f:
    pickle.dump(model_package, f)

print(f"\n✅ Modelo guardado exitosamente: {model_filename}")

# También guardar con joblib (alternativa más eficiente)
joblib_filename = f'/home/claude/modelos_guardados/best_model_{best_model_name.replace(" ", "_")}_{timestamp}.joblib'
joblib.dump(model_package, joblib_filename)
print(f"✅ Modelo guardado con joblib: {joblib_filename}")

# Guardar tabla de resultados
results_df.to_csv('/home/claude/modelos_guardados/model_comparison_results.csv', index=False)
print(f"✅ Tabla de resultados guardada: model_comparison_results.csv")

# Función para hacer predicciones con el modelo guardado
def predict_with_saved_model(model_path, new_data):
    """
    Función para cargar el modelo y hacer predicciones
    
    Parameters:
    -----------
    model_path : str
        Ruta al archivo del modelo guardado
    new_data : dict
        Diccionario con las características de entrada
        Ejemplo: {
            'crop ID': 'Wheat',
            'soil_type': 'Black Soil',
            'Seedling Stage': 'Germination',
            'MOI': 50,
            'temp': 25,
            'humidity': 70
        }
    
    Returns:
    --------
    dict : Predicción y probabilidad
    """
    # Cargar modelo
    with open(model_path, 'rb') as f:
        package = pickle.load(f)
    
    model = package['model']
    scaler = package['scaler']
    encoders = package['label_encoders']
    
    # Procesar entrada
    crop_encoded = encoders['crop'].transform([new_data['crop ID']])[0]
    soil_encoded = encoders['soil'].transform([new_data['soil_type']])[0]
    seedling_encoded = encoders['seedling'].transform([new_data['Seedling Stage']])[0]
    
    humidity_cleaned = min(new_data['humidity'], 100)
    temp_humidity_ratio = new_data['temp'] / (humidity_cleaned + 1)
    moi_temp_interaction = new_data['MOI'] * new_data['temp']
    temp_squared = new_data['temp'] ** 2
    humidity_squared = humidity_cleaned ** 2
    moi_squared = new_data['MOI'] ** 2
    
    # Crear array de características
    features = np.array([[
        crop_encoded, soil_encoded, seedling_encoded, new_data['MOI'],
        new_data['temp'], humidity_cleaned, temp_humidity_ratio,
        moi_temp_interaction, temp_squared, humidity_squared, moi_squared
    ]])
    
    # Escalar
    features_scaled = scaler.transform(features)
    
    # Predicción
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0] if hasattr(model, 'predict_proba') else None
    
    return {
        'prediction': 'Éxito' if prediction == 1 else 'Fracaso',
        'prediction_value': int(prediction),
        'probability': probability.tolist() if probability is not None else None
    }

# Guardar función de predicción como script separado
prediction_script = f"""
import pickle
import numpy as np

def predict_crop_result(model_path, crop_id, soil_type, seedling_stage, moi, temp, humidity):
    '''
    Predice el resultado del cultivo basado en las características de entrada
    
    Parámetros:
    -----------
    model_path : str - Ruta al modelo guardado
    crop_id : str - Tipo de cultivo (ej: 'Wheat', 'Rice', etc.)
    soil_type : str - Tipo de suelo (ej: 'Black Soil', 'Clay Soil', etc.)
    seedling_stage : str - Etapa de plántula (ej: 'Germination', 'Vegetative', etc.)
    moi : int - Índice de humedad del suelo (0-100)
    temp : int - Temperatura (°C)
    humidity : int - Humedad ambiental (%)
    
    Retorna:
    --------
    dict - Predicción y probabilidades
    '''
    # Cargar modelo
    with open(model_path, 'rb') as f:
        package = pickle.load(f)
    
    model = package['model']
    scaler = package['scaler']
    encoders = package['label_encoders']
    
    # Codificar variables categóricas
    crop_encoded = encoders['crop'].transform([crop_id])[0]
    soil_encoded = encoders['soil'].transform([soil_type])[0]
    seedling_encoded = encoders['seedling'].transform([seedling_stage])[0]
    
    # Procesar humedad
    humidity_cleaned = min(humidity, 100)
    
    # Crear características derivadas
    temp_humidity_ratio = temp / (humidity_cleaned + 1)
    moi_temp_interaction = moi * temp
    temp_squared = temp ** 2
    humidity_squared = humidity_cleaned ** 2
    moi_squared = moi ** 2
    
    # Crear array de características
    features = np.array([[
        crop_encoded, soil_encoded, seedling_encoded, moi,
        temp, humidity_cleaned, temp_humidity_ratio,
        moi_temp_interaction, temp_squared, humidity_squared, moi_squared
    ]])
    
    # Escalar
    features_scaled = scaler.transform(features)
    
    # Predicción
    prediction = model.predict(features_scaled)[0]
    
    result = {{
        'prediction': 'Éxito' if prediction == 1 else 'Fracaso',
        'prediction_value': int(prediction)
    }}
    
    if hasattr(model, 'predict_proba'):
        probability = model.predict_proba(features_scaled)[0]
        result['probability_fracaso'] = f"{{probability[0]*100:.2f}}%"
        result['probability_exito'] = f"{{probability[1]*100:.2f}}%"
    
    return result

# Ejemplo de uso:
if __name__ == "__main__":
    # Ejemplo de predicción
    result = predict_crop_result(
        model_path='{model_filename}',
        crop_id='Wheat',
        soil_type='Black Soil',
        seedling_stage='Germination',
        moi=50,
        temp=25,
        humidity=70
    )
    print("Resultado de predicción:")
    print(result)
"""

with open('/home/claude/modelos_guardados/prediccion_facil.py', 'w') as f:
    f.write(prediction_script)

print("✅ Script de predicción guardado: prediccion_facil.py")

# Ejemplo de uso del modelo
print("\n" + "="*80)
print("EJEMPLO DE PREDICCIÓN CON EL MODELO GUARDADO")
print("="*80)

ejemplo_entrada = {
    'crop ID': 'Wheat',
    'soil_type': 'Black Soil',
    'Seedling Stage': 'Germination',
    'MOI': 50,
    'temp': 25,
    'humidity': 70
}

print("\n📥 Entrada de ejemplo:")
for key, value in ejemplo_entrada.items():
    print(f"  {key}: {value}")

resultado_ejemplo = predict_with_saved_model(model_filename, ejemplo_entrada)
print("\n📤 Predicción:")
print(f"  Resultado: {resultado_ejemplo['prediction']}")
if resultado_ejemplo['probability'] is not None:
    print(f"  Probabilidad Fracaso: {resultado_ejemplo['probability'][0]*100:.2f}%")
    print(f"  Probabilidad Éxito: {resultado_ejemplo['probability'][1]*100:.2f}%")

print("\n" + "="*80)
print("RESUMEN FINAL DEL PROYECTO")
print("="*80)

print(f"""
✅ PROYECTO COMPLETADO EXITOSAMENTE

📊 Dataset Procesado:
   - Total de registros: {len(df)}
   - Características originales: 7
   - Características finales (con ingeniería): {len(feature_cols)}
   - Balance de clases: {'Desbalanceado (SMOTE aplicado)' if use_smote else 'Balanceado'}

🤖 Modelos Evaluados: {len(models)}
   - Mejor modelo: {best_model_name}
   - F1-Score: {best_model_f1:.4f}
   - Accuracy: {results_df.iloc[0]['Accuracy']:.4f}
   - Precision: {results_df.iloc[0]['Precision']:.4f}
   - Recall: {results_df.iloc[0]['Recall']:.4f}

💾 Archivos Generados:
   - Modelo principal: {model_filename}
   - Modelo joblib: {joblib_filename}
   - Script de predicción: prediccion_facil.py
   - Resultados comparativos: model_comparison_results.csv
   - Visualizaciones: 9 gráficos en /visualizaciones/

📁 Estructura de archivos:
   /home/claude/
   ├── modelos_guardados/
   │   ├── best_model_*.pkl
   │   ├── best_model_*.joblib
   │   ├── prediccion_facil.py
   │   └── model_comparison_results.csv
   └── visualizaciones/
       ├── 01_correlation_matrix.png
       ├── 02_target_distribution.png
       ├── 03_boxplots.png
       ├── 04_categorical_distributions.png
       ├── 05_pairplot.png
       ├── 06_model_comparison.png
       ├── 07_confusion_matrix.png
       ├── 08_roc_pr_curves.png
       └── 09_feature_importance.png

🎯 Próximos Pasos:
   1. Usar prediccion_facil.py para hacer predicciones en nuevos datos
   2. Integrar el modelo en una aplicación de producción
   3. Monitorear el rendimiento del modelo con datos nuevos
   4. Reentrenar periódicamente con datos actualizados

¡Proyecto de Minería de Datos completado con éxito siguiendo CRISP-DM!
""")
