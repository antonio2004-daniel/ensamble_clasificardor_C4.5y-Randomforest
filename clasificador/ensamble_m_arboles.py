import numpy as np
import subprocess
import tempfile
import os
from collections import defaultdict
from sklearn.model_selection import KFold


class Ensamble:
    """Ensamble propio con J48 (C4.5), bootstrap,
    evaluación OOB, tu predicción por reglas
    y votación ponderada con los K mejores árboles
    """

    def __init__(self, numero_arboles=10, minimo_instancias=5,
                 proporcion_atributos=0.7, mejores_k=5, con_reemplazo=True):
        self.numero_arboles = numero_arboles
        self.minimo_instancias = minimo_instancias
        self.proporcion_atributos = proporcion_atributos
        self.mejores_k = mejores_k
        self.con_reemplazo = con_reemplazo
        self.modelos = []
        self.arboles_entrenados = []

    # ========================= GUARDAR ARFF =========================

    def _guardar_arff(self, X, y, filename):
        with open(filename, 'w') as f:
            f.write('@relation ensamble\n\n')
            for i in range(X.shape[1]):
                f.write(f'@attribute a{i} numeric\n')

            clases_unicas = ','.join(map(str, sorted(np.unique(y).astype(int))))
            f.write(f'@attribute clase {{{clases_unicas}}}\n\n@data\n')

            for i in range(len(X)):
                f.write(','.join(map(str, X[i])) + f',{int(y[i])}\n')

    # ========================= ENTRENAR CON J48 =========================

    def _entrenar_weka(self, X, y, id_arbol):

        temp_dir = tempfile.gettempdir()
        arff_file = os.path.join(temp_dir, f'arbol_{id_arbol}.arff')
        model_file = os.path.join(temp_dir, f'modelo_{id_arbol}.model')

        self._guardar_arff(X, y, arff_file)

        cmd = [
            'java', '-cp', r"C:\Program Files\Weka-3-9-6\weka.jar",
            'weka.classifiers.trees.J48',
            '-t', arff_file,
            '-C', '0.25',
            '-M', str(self.minimo_instancias),
            '-d', model_file
        ]

        resultado = subprocess.run(cmd, capture_output=True, text=True)

        return {
            'model_file': model_file,
            'arff_file': arff_file,
            'tree_text': resultado.stdout
        }

    # ========================= EXTRAER REGLAS =========================

    def _extraer_reglas_weka(self, arbol_weka):
        tree_text = arbol_weka.get('tree_text', '')
        lineas = tree_text.splitlines()

        grabando = False
        reglas = []
        pila = []

        for linea in lineas:
            texto = linea.rstrip()

            if not grabando:
                if texto.strip().startswith('='):
                    grabando = True
                continue

            limpio = texto.strip()

            if not limpio:
                continue

            if limpio.startswith('Number of Leaves') or limpio.startswith('Size of the tree'):
                break

            profundidad = texto.count('|')
            contenido = texto.replace('|', '').strip()

            if len(pila) > profundidad:
                pila = pila[:profundidad]

            if ':' in contenido:
                condicion, resto = contenido.split(':', 1)
                condicion = condicion.strip()

                if condicion:
                    pila.append(condicion)

                clase = self._extraer_clase_leaf(resto)

                reglas.append({
                    'condiciones': list(pila),
                    'clase': clase
                })

                if condicion and pila:
                    pila.pop()
            else:
                if len(pila) == profundidad:
                    pila.append(contenido)
                else:
                    if pila:
                        pila[-1] = contenido
                    else:
                        pila.append(contenido)

        return reglas if reglas else [{'condiciones': [], 'clase': 0}]

    def _extraer_clase_leaf(self, texto_leaf):
        token = texto_leaf.strip().split()[0]
        token = token.replace('(', '').replace(')', '')
        try:
            return int(float(token))
        except ValueError:
            return 0

    # ========================= REGLAS =========================

    def _cumple_condicion(self, ejemplo, condicion):

        if not condicion:
            return True

        partes = condicion.split()
        if len(partes) < 3:
            return True

        atributo = partes[0]
        operador = partes[1]

        try:
            valor = float(partes[2])
        except ValueError:
            return True

        try:
            idx = int(atributo.replace('a', ''))
        except ValueError:
            return True

        valor_ejemplo = ejemplo[idx]

        if operador == '<=':
            return valor_ejemplo <= valor
        if operador == '<':
            return valor_ejemplo < valor
        if operador == '>=':
            return valor_ejemplo >= valor
        if operador == '>':
            return valor_ejemplo > valor
        if operador in ('=', '=='):
            return valor_ejemplo == valor

        return True

    def _predecir_con_reglas(self, reglas, X):
        predicciones = []

        for ejemplo in X:
            predicho = None

            for regla in reglas:
                if all(self._cumple_condicion(ejemplo, condicion) for condicion in regla['condiciones']):
                    predicho = regla['clase']
                    break

            if predicho is None:
                predicho = reglas[0]['clase'] if reglas else 0

            predicciones.append(predicho)

        return np.array(predicciones)

    # ========================= BOOTSTRAP + OOB =========================

    def _muestreo_bootstrap(self, X, y):
        n = len(X)

        indices = np.random.choice(n, size=n, replace=self.con_reemplazo)

        X_boot = X[indices]
        y_boot = y[indices]

        # OUT OF BAG
        indices_oob = np.setdiff1d(np.arange(n), indices)

        X_oob = X[indices_oob]
        y_oob = y[indices_oob]

        return X_boot, y_boot, X_oob, y_oob

    # ========================= FIT =========================

    def fit(self, X, y):
        n_samples, n_features = X.shape

        numero_atributos_muestra = max(1, int(n_features * self.proporcion_atributos))

        for i in range(self.numero_arboles):

            X_muestra, y_muestra, X_oob, y_oob = self._muestreo_bootstrap(X, y)

            atributos_seleccionados = np.random.choice(
                n_features, numero_atributos_muestra, replace=False
            )

            X_muestra_sub = X_muestra[:, atributos_seleccionados]

            arbol_weka = self._entrenar_weka(X_muestra_sub, y_muestra, i + 1)

            reglas = self._extraer_reglas_weka(arbol_weka)

            # Evaluación SOLO con tu predicción sobre OOB
            if len(X_oob) > 0:
                X_oob_sub = X_oob[:, atributos_seleccionados]
                predicciones_oob = self._predecir_con_reglas(reglas, X_oob_sub)
                exactitud = np.mean(predicciones_oob == y_oob)
            else:
                exactitud = 0

            clase_fallback = int(np.bincount(y_muestra.astype(int)).argmax())

            self.arboles_entrenados.append(reglas)

            self.modelos.append({
                'atributos': atributos_seleccionados,
                'exactitud': exactitud,
                'clase_fallback': clase_fallback
            })

        # Ordenar por exactitud y quedarnos con los mejores
        orden = np.argsort([-m['exactitud'] for m in self.modelos])

        self.modelos = [self.modelos[i] for i in orden]
        self.arboles_entrenados = [self.arboles_entrenados[i] for i in orden]

        return self

    # ========================= PREDICT =========================

    def predict(self, X):

        if not self.arboles_entrenados:
            raise ValueError("El ensamble no ha sido entrenado")

        k = min(self.mejores_k, len(self.arboles_entrenados))

        mejores_modelos = self.modelos[:k]
        mejores_arboles = self.arboles_entrenados[:k]

        n_muestras = X.shape[0]

        votos = [defaultdict(float) for _ in range(n_muestras)]

        for modelo, reglas in zip(mejores_modelos, mejores_arboles):

            X_sub = X[:, modelo['atributos']]
            predicciones = self._predecir_con_reglas(reglas, X_sub)

            peso = max(modelo['exactitud'], 1e-3)

            for idx, pred in enumerate(predicciones):
                votos[idx][int(pred)] += peso

        pred_final = []

        for idx, voto in enumerate(votos):

            if voto:
                pred = max(voto, key=voto.get)
            else:
                pred = mejores_modelos[0]['clase_fallback']

            pred_final.append(pred)

        return np.array(pred_final)


# ========================= MAIN =========================

def main():

    datos = np.loadtxt('Dw-1.txt', delimiter=',')

    X = datos[:, :-1]
    y = datos[:, -1].astype(int)

    print(f"Datos: {len(X)} ejemplos, {X.shape[1]} atributos")

    m = int(input("Número de árboles [10]: ").strip() or "10")
    prop = float(input("Proporción de atributos [0.7]: ").strip() or "0.7")
    k = int(input("Mejores K árboles para predicción [5]: ").strip() or "5")

    reemplazo_input = input(
        "¿Muestreo con reemplazo? [s/n, s=Sí, n=No, por defecto s]: "
    ).strip().lower()

    con_reemplazo = True if reemplazo_input in ("", "s", "si", "sí") else False

    ensamble = Ensamble(
        numero_arboles=m,
        proporcion_atributos=prop,
        mejores_k=k,
        con_reemplazo=con_reemplazo
    )

    ensamble.fit(X, y)

    tipo_muestreo = "con reemplazo" if con_reemplazo else "sin reemplazo"

    print(f"\nEnsamble de {m} árboles entrenado ({tipo_muestreo}, usando mejores {k})")

    # ================= VALIDACIÓN CRUZADA =================

    print("\nValidación cruzada ...")

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    puntuaciones = []

    for fold, (idx_train, idx_test) in enumerate(kfold.split(X), 1):

        X_train, X_test = X[idx_train], X[idx_test]
        y_train, y_test = y[idx_train], y[idx_test]

        modelo = Ensamble(
            numero_arboles=m,
            proporcion_atributos=prop,
            mejores_k=k,
            con_reemplazo=con_reemplazo
        )

        modelo.fit(X_train, y_train)

        predicciones = modelo.predict(X_test)

        exactitud = np.mean(predicciones == y_test)

        puntuaciones.append(exactitud)

        print(f"Fold {fold}: Exactitud = {exactitud:.4f}")

    puntuaciones = np.array(puntuaciones)

    print(f"\nExactitud promedio: {puntuaciones.mean():.4f}")
    print(f"Desv. estándar: {puntuaciones.std():.4f}")
    print(f"Error promedio: {1 - puntuaciones.mean():.4f}")

    # ================= CLASE GANADORA GLOBAL =================

    clases_predichas = ensamble.predict(X)

    clase_ganadora = np.bincount(clases_predichas.astype(int)).argmax()

    print(f"\nClase ganadora global en todo el conjunto: {clase_ganadora}")


if __name__ == "__main__":
    main()
