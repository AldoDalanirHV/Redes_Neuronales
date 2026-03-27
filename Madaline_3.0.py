import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image



# CLASE ADALINE INDIVIDUAL (La neurona base)
class AdalineNode:
    def __init__(self, n_inputs, alpha=0.001, error_min=0.0001, max_epochs=500):
        self.w = np.random.uniform(-.1, .1, n_inputs + 1)  # Pesos pequeños antes estaban en -0.1, 0.1, n_inputs + 1
        self.alpha = alpha
        self.error_min = error_min
        self.max_epochs = max_epochs
        self.errores = []

    def train(self, X, y, id_neurona):
        """Entrena esta neurona específica para reconocer SU número."""
        epoch = 0

        while epoch < self.max_epochs:
            error_global = 0.0

            for p in range(len(X)):
                x_p = X[p]
                y_d = y[p]  # Esto será 1 si es su número, -1 si no lo es

                # Bias y cálculo lineal
                x_ext = np.insert(x_p, 0, 1)
                y_p = np.dot(self.w, x_ext)
                e_p = y_d - y_p

                # Regla Delta (LMS)
                self.w += self.alpha * e_p * x_ext
                error_global += e_p ** 2

            error_global /= len(X)
            self.errores.append(error_global)

            if error_global < self.error_min:
                break
            epoch += 1

        # Solo imprimimos el resultado final de cada neurona para no saturar la consola
        print(f" -> Neurona {id_neurona}: Terminó en iteración {epoch} | Error final: {round(error_global,10)}")

    def predict_linear(self, x):
        """Retorna el valor puro (confianza) de la neurona."""
        x_ext = np.insert(x, 0, 1)
        return np.dot(self.w, x_ext)



# CLASE MADALINE (El cerebro que controla las 10 neuronas)
class MadalineNetwork:
    def __init__(self, n_inputs, n_clases=10, alpha=0.001, error_min=0.01, max_epochs=1000):
        self.n_clases = n_clases
        self.neuronas = [
            AdalineNode(n_inputs, alpha=alpha, error_min=error_min, max_epochs=max_epochs)
            for _ in range(n_clases)
        ]

    def train(self, X, y):
        print("\n" + "=" * 50)
        print("ENTRENANDO LA RED MADALINE (10 NEURONAS)...")
        print("=" * 50)

        # Entrenamos cada neurona por separado
        for i in range(self.n_clases):
            # PREPARACIÓN DE DATOS ONE-VS-ALL:
            # Si la etiqueta real es 'i', la neurona 'i' debe sacar 1.
            # Si la etiqueta es cualquier otra, la neurona 'i' debe sacar -1.
            y_binario = np.where(y == i, 1, -1)

            self.neuronas[i].train(X, y_binario, id_neurona=i)

    def predict(self, x):
        """
        Le pregunta a las 10 neuronas. La que tenga el valor más alto gana.
        """
        respuestas = []
        for neurona in self.neuronas:
            respuestas.append(neurona.predict_linear(x))

        # np.argmax devuelve el INDICE del valor más alto (que corresponde al número 0-9)
        clase_ganadora = np.argmax(respuestas)
        return clase_ganadora

    def plot_errors(self):
        """Grafica el error de cada neurona."""
        plt.figure(figsize=(10, 6))
        for i, neurona in enumerate(self.neuronas):
            plt.plot(neurona.errores, label=f'Neurona {i}')

        plt.title('Evolución del Error de cada Neurona')
        plt.xlabel('Épocas')
        plt.ylabel('MSE')
        plt.legend()
        plt.grid(True)
        plt.show()


# MANEJO DE IMÁGENES
def preparar_imagen(ruta_imagen):
    img = Image.open(ruta_imagen).convert('L')
    img = img.resize((13, 13))  # Aseguramos dimensión por si acaso
    matriz = np.array(img)
    vector = np.where(matriz < 128, 1, -1)
    return vector.flatten()


def cargar_datos_multiclase(ruta_base, tipo="entrenamiento"):
    """
    Recorre las carpetas 0, 1, 2... 9 dentro de 'entrenamiento' o 'prueba'.
    """
    X = []
    y = []
    ruta_fase = os.path.join(ruta_base, tipo)

    print(f"Cargando {tipo}...")

    # Asumimos que existen carpetas llamadas "0", "1", ... "9"
    for etiqueta in range(10):
        carpeta_clase = os.path.join(ruta_fase, str(etiqueta))

        if not os.path.exists(carpeta_clase):
            print(f"Advertencia: No se encontró la carpeta {carpeta_clase}")
            continue

        archivos = [f for f in os.listdir(carpeta_clase) if f.endswith(".png")]

        for archivo in archivos:
            ruta_img = os.path.join(carpeta_clase, archivo)
            vector = preparar_imagen(ruta_img)
            X.append(vector)
            y.append(etiqueta)  # Guardamos el número real (0-9)

    return np.array(X), np.array(y)


# MAIN
def main():
    # 1. RUTA PRINCIPAL (Ajusta esto a tu carpeta)
    # Estructura esperada:
    # dataset/
    #    entrenamiento/
    #       0/ (5 imagenes)
    #       1/ (5 imagenes)...
    #    prueba/
    #       0/ (2 imagenes)...
    ruta_dataset = r"/home/aldirris/Escritorio/Madaline/dataset_numeros/"  #Cambien la ruta la cual estaran los nuneros a probar

    # 2. Cargar datos
    X_train, y_train = cargar_datos_multiclase(ruta_dataset, "entrenamiento")
    X_test, y_test = cargar_datos_multiclase(ruta_dataset, "prueba")

    print(f"\nTotal Patrones Entrenamiento: {len(X_train)}")  # Deberían ser 50
    print(f"Total Patrones Prueba: {len(X_test)}")  # Deberían ser 20

    if len(X_train) == 0:
        print("Error: No se cargaron datos. Verifica tus rutas.")
        return

    n_inputs = len(X_train[0])  # 169

    # 3. Configurar Red
    alpha = float(input("\nIngrese la tasa de aprendizaje: "))
    error_min = float(input("Ingresa el error cuadratico: "))
    max_epochs = int(input("Ingrese Max Epocas: "))
    madaline = MadalineNetwork(
    n_inputs=n_inputs,
    alpha=alpha,
    error_min=error_min,
    max_epochs=max_epochs
    )

    # 4. Entrenar
    madaline.train(X_train, y_train)

    # 5. Evaluar
    print("\n" + "=" * 50)
    print("RESULTADOS FINALES")
    print("=" * 50)

    def evaluar(X, y, fase):
        aciertos = 0
        total = len(X)
        print(f"\n--- Fase de {fase} ---")
        for i in range(total):
            prediccion = madaline.predict(X[i])
            real = y[i]
            estado = "CORRECTO" if prediccion == real else "ERROR"
            if prediccion == real: aciertos += 1

            # Imprimir detalle de cada patrón
            print(f"Patrón {i}: Real={real} -> Predicho={prediccion} [{estado}]")

        print(f"\nEficiencia en {fase}: {aciertos}/{total} ({(aciertos / total) * 100}%)")

    evaluar(X_train, y_train, "ENTRENAMIENTO")
    evaluar(X_test, y_test, "PRUEBA")

    # 6. Gráfica
    madaline.plot_errors()


if __name__ == "__main__":
    main()