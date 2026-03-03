# Fórmula: v' = v / 10^j
import pandas as pd
import numpy as np

df = pd.read_csv('ST1.txt', header=None)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]   
X_normalized = X.copy()
for col in X.columns:
    max_abs = X[col].abs().max()
    if max_abs > 0:
        j = np.ceil(np.log10(max_abs)) # Calcular j: menor entero tal que max(|v'|) < 1
        divisor = 10 ** j
    else:
        print("Columna con todos ceros; se mantiene en 0 tras el escalado.")
        X_normalized[col] = 0
        continue
    
    X_normalized[col] = X[col] / divisor
X_normalized.to_csv('escalado_decimal.txt', header=False, index=False)
