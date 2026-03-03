# Fórmula Z-Score: z = (x - μ) / σ
import pandas as pd
df = pd.read_csv('ST1.txt', header=None)
X = df.iloc[:, :-1]  # Todas las columnas excepto la última (atributos)
y = df.iloc[:, -1]   # Última columna (clase)

media = X.mean()  # media de cada atributo o colnuna
desviacion = X.std()  # desviación estándar de cada atributo o columna

# tenemos que que no haya desviación estándar = 0  es decir que todos los valores sean iguales
if (desviacion == 0).any():
    print("Hay columnas con todos los valores iguales, no podemos aplicar Z-Score.")
    exit()

X_normalized = (X - media) / desviacion

# Guardar  Z-Score
X_normalized.to_csv('zscore.txt', header=False, index=False)

#Tambien podemos normalizar usando Mean Absolute Deviation que es la variación
mad = (X - media).abs().mean()
if (mad == 0).any():
    print("Hay columnas con todos los valores iguales, no podemos aplicar MAD.")
    exit()

X_normalized_mad = (X - media) / mad
# Guardar 
X_normalized_mad.to_csv('zscore-variacion.txt', header=False, index=False)
