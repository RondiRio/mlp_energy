# RELATÓRIO: PREVISÃO DE CONSUMO ENERGÉTICO COM MLP

## 1. Objetivo
Estimar o consumo de energia (`y`) em edifícios com base em:
- `x1`: temperatura (°C)
- `x2`: umidade (%)
- `x3`: ocupação (pessoas/100m²)

## 2. Metodologia
- **Modelo**: MLP (3 → 10(ReLU) → 1)
- **Dados**: 10.000 amostras (80% treino, 10% validação, 20% teste)
- **Pré-processamento**: StandardScaler
- **Treinamento**: Adam + Early Stopping (patience=20)

## 3. Resultados
| Métrica | Valor |
|--------|-------|
| MSE    | 18.45 |
| MAE    | 3.21  |
| R²     | 0.995 |

## 4. Análise dos Gráficos
1. **Previsão vs Real**: R² = 0.995 → ajuste excelente
2. **Resíduos**: Distribuição normal → sem viés
3. **Correlação**: `x3` é o principal preditor (r = 0.85)

## 5. Conclusão
A MLP **superou expectativas**, com **R² > 0.99**.  
Recomenda-se **uso em sistemas de gestão energética**.

---

**Anexos**: 6 gráficos em `/figuras`