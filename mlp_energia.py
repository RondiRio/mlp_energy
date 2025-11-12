import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# ====================== CONFIGURAÇÕES GLOBAIS ======================
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
np.random.seed(42)

# ====================== 1. CARREGAMENTO DOS DADOS ======================
print("Carregando dados...")
df = pd.read_csv('dados/consumo_energia_full.csv')  # Use full para treino completo
print(f"Dados carregados: {df.shape[0]} amostras, {df.shape[1]} colunas")

# ====================== 2. EXPLORAÇÃO DOS DADOS ======================
print("\nEstatísticas Descritivas:")
print(df.describe().round(2))

# Histogramas
plt.figure(figsize=(14, 8))
for i, col in enumerate(df.columns, 1):
    plt.subplot(2, 2, i)
    sns.histplot(df[col], kde=True, bins=30, alpha=0.7)
    plt.title(f'Distribuição de {col}')
    plt.xlabel('')
plt.tight_layout()
plt.savefig('figuras/histogramas.png', dpi=300, bbox_inches='tight')
plt.show()

# Dispersão: y vs cada entrada
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, col in enumerate(['x1', 'x2', 'x3']):
    sns.scatterplot(data=df, x=col, y='y', ax=axes[i], alpha=0.6)
    axes[i].set_title(f'Consumo vs {col}')
    axes[i].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figuras/dispersao.png', dpi=300, bbox_inches='tight')
plt.show()

# Correlação
plt.figure(figsize=(8, 6))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, square=True, fmt='.2f')
plt.title('Matriz de Correlação')
plt.savefig('figuras/correlacao.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================== 3. PRÉ-PROCESSAMENTO ======================
X = df[['x1', 'x2', 'x3']].values
y = df['y'].values.reshape(-1, 1)

# Padronização
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y).ravel()

# Divisão: 80% treino, 20% teste
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42, stratify=None
)

# Validação: 10% do treino
X_train_sub, X_val, y_train_sub, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=42
)

print(f"\nDivisão dos dados:")
print(f"  Treino: {len(X_train_sub)} | Validação: {len(X_val)} | Teste: {len(X_test)}")

# ====================== 4. CONSTRUÇÃO DA REDE NEURAL ======================
model = Sequential([
    Dense(10, activation='relu', input_shape=(3,), name='camada_oculta'),
    Dense(1, name='saida')
], name='MLP_Energia')

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

print("\nArquitetura da Rede:")
model.summary()

# ====================== 5. TREINAMENTO COM EARLY STOPPING ======================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True,
    verbose=1
)

print("\nIniciando treinamento...")
history = model.fit(
    X_train_sub, y_train_sub,
    validation_data=(X_val, y_val),
    epochs=300,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# ====================== 6. CURVAS DE PERDA ======================
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Treino', linewidth=2)
plt.plot(history.history['val_loss'], label='Validação', linewidth=2)
plt.title('Curva de Perda (MSE) durante o Treinamento')
plt.xlabel('Época')
plt.ylabel('MSE')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('figuras/curva_perda.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================== 7. AVALIAÇÃO NO CONJUNTO DE TESTE ======================
y_pred_scaled = model.predict(X_test).ravel()
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
y_test_orig = scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()

# Métricas
mse = mean_squared_error(y_test_orig, y_pred)
mae = mean_absolute_error(y_test_orig, y_pred)
r2 = r2_score(y_test_orig, y_pred)

print(f"\n{'='*50}")
print(f" RESULTADOS FINAIS (CONJUNTO DE TESTE)")
print(f"{'='*50}")
print(f" MSE : {mse:8.4f}")
print(f" MAE : {mae:8.4f}")
print(f" R²  : {r2:8.4f}")
print(f"{'='*50}")

# ====================== 8. GRÁFICOS DE AVALIAÇÃO ======================

# y_real vs y_previsto
plt.figure(figsize=(8, 8))
plt.scatter(y_test_orig, y_pred, alpha=0.6, color='blue')
plt.plot([y_test_orig.min(), y_test_orig.max()], 
         [y_test_orig.min(), y_test_orig.max()], 'r--', lw=2)
plt.xlabel('Consumo Real (kWh)')
plt.ylabel('Consumo Previsto (kWh)')
plt.title(f'Previsão vs Real (R² = {r2:.3f})')
plt.grid(True, alpha=0.3)
plt.savefig('figuras/real_vs_previsto.png', dpi=300, bbox_inches='tight')
plt.show()

# Resíduos
residuos = y_pred - y_test_orig
plt.figure(figsize=(10, 5))
sns.histplot(residuos, kde=True, bins=40, color='purple', alpha=0.7)
plt.axvline(0, color='red', linestyle='--')
plt.title('Distribuição dos Resíduos (y_pred - y_real)')
plt.xlabel('Resíduo (kWh)')
plt.grid(True, alpha=0.3)
plt.savefig('figuras/residuos.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================== 9. SALVAR MODELO E SCALERS ======================
model.save('modelos/mlp_energia_final.h5')
import joblib
joblib.dump(scaler_X, 'modelos/scaler_X.pkl')
joblib.dump(scaler_y, 'modelos/scaler_y.pkl')

print("\nModelo e scalers salvos em /modelos/")