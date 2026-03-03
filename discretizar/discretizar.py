import os
import numpy as np
from math import log2

def calcular_entropia(etiquetas):
    if len(etiquetas) == 0:
        return 0
    _, conteos = np.unique(etiquetas, return_counts=True)
    probabilidades = conteos / len(etiquetas)
    entropia = -sum(p * log2(p) for p in probabilidades if p > 0)
    return entropia


def calcular_ganancia_informacion(datos, etiquetas, punto_corte):
    entropia_total = calcular_entropia(etiquetas)
    izq_mask = datos <= punto_corte
    der_mask = datos > punto_corte

    etiquetas_izq = etiquetas[izq_mask]
    etiquetas_der = etiquetas[der_mask]
    
    n = len(etiquetas)
    p_izq = len(etiquetas_izq) / n
    p_der = len(etiquetas_der) / n
    
    ganancia = entropia_total - (p_izq * calcular_entropia(etiquetas_izq) + 
                                  p_der * calcular_entropia(etiquetas_der))
    
    return ganancia


def discretizar_columna_cuartiles(datos, etiquetas, num_cotas):
    valores_unicos = np.unique(datos)
    if len(valores_unicos) <= 1:
        return []

    num_cotas = min(num_cotas, len(valores_unicos) - 1)
    num_candidatos = num_cotas + 2
    percentiles = [100 * i / num_candidatos for i in range(1, num_candidatos)]
    cotas_candidatas = [np.percentile(datos, p) for p in percentiles]
    ganancias_candidatas = [calcular_ganancia_informacion(datos, etiquetas, c) for c in cotas_candidatas]
    indices_mejores = sorted(np.argsort(ganancias_candidatas)[::-1][:num_cotas])
    return [cotas_candidatas[i] for i in indices_mejores]


def discretizar_entropia(archivo='minmax.txt'):
    datos = np.loadtxt(archivo, delimiter=',')
    X = datos[:, :-1]
    y = datos[:, -1].astype(int)

    try:
        num_cotas = int(input("\n¿Cuántas cotas desea? [default=3]: ") or "3")
    except ValueError:
        num_cotas = 3
    if num_cotas < 1:
        num_cotas = 3

    datos_discretizados = np.zeros_like(X, dtype=int)
    for i in range(X.shape[1]):
        cotas = discretizar_columna_cuartiles(X[:, i], y, num_cotas)
        for cota in cotas:
            datos_discretizados[:, i] += (X[:, i] > cota).astype(int)

    nombre_base = os.path.splitext(os.path.basename(archivo))[0]
    archivo_salida = f'{nombre_base}_discretizado_entropia_{num_cotas}cotas_{num_cotas+1}bins.txt'
    salida = np.column_stack((datos_discretizados, y))
    np.savetxt(archivo_salida, salida, delimiter=',', fmt='%d')
    return archivo_salida


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        archivo = sys.argv[1]
    else:
        archivo = 'minmax.txt'
    
    discretizar_entropia(archivo)
