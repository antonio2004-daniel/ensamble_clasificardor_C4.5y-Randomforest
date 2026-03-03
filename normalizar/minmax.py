# Fórmula: v'_i = ((v_i - min_A) / (max_A - min_A)) * (new_max_A - new_min_A) + new_min_A
import pandas as pd

new_min = float(input("Valor mínimo del nuevo rango: "))
new_max = float(input("Valor máximo del nuevo rango: "))

# Leer archivo Cmi archivo sin titulos de cada colmna
df = pd.read_csv('ST1.txt', header=None)

X = df.iloc[:, :-1]  # Todas las columnas excepto la última, este van a ser los atrubutos
y = df.iloc[:, -1]   # Última columna que sería la clase  

min_vals = X.min()  #  mínimo de cada columna
max_vals = X.max()  #  máximo de cada columna

if (max_vals == min_vals).any():
    print("Hay columnas con todos los valores igules, no podemos apliacar Min-Max.")
    exit()

X_normalized = ((X - min_vals) / (max_vals - min_vals)) * (new_max - new_min) + new_min

# Guardar 
X_normalized.to_csv('minmax.txt', header=False, index=False)
