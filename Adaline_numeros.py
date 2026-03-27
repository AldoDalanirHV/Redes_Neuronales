import numpy as np  # Librería para manejo de vectores y operaciones matemáticas
import matplotlib.pyplot as plt  # Librería para graficar
import os  # NUEVO: Para leer las carpetas
from PIL import Image  # NUEVO: Para procesar las imágenes

class Adaline:
    def __init__(self, n_inputs, alpha=0.01, error_min=0.01,
                 max_epochs=1000, tol=1e-6):
        self.alpha = alpha
        self.error_min = error_min
        self.max_epochs = max_epochs
        self.tol = tol
        # Vector de pesos iniciales aleatorios
        self.w = np.random.uniform(-0.5, 0.5, n_inputs + 1)
        # Variables para almacenar qué clases usó el usuario
        self.clase_alta = 1
        self.clase_baja = -1
        # Lista para guardar la evolución del error global
        self.errores = []

    def train(self, X, y):
        # Detectar dinámicamente las clases ingresadas por el usuario
        self.clase_alta = np.max(y)
        self.clase_baja = np.min(y)
        # Traducción interna a formato bipolar (-1 y 1) para el entrenamiento matemático
        y_interno = np.where(y == self.clase_alta, 1, -1)
        epoch = 0
        prev_error = float("inf")
        print("\n" + "=" * 50)
        print("INICIANDO ENTRENAMIENTO...")
        print("=" * 50)
        # Ciclo principal de entrenamiento
        while epoch < self.max_epochs:
            error_global = 0.0
            # Recorrer todos los patrones de entrenamiento
            for p in range(len(X)):
                x_p = X[p]
                y_d = y_interno[p]
                # Entrada extendida:
                x_ext = np.insert(x_p, 0, 1)
                # Salida lineal de ADALINE:
                y_p = np.dot(self.w, x_ext)
                # Error del patrón (usando la salida interna)
                e_p = y_d - y_p
                # Regla de aprendizaje LMS
                self.w += self.alpha * e_p * x_ext
                # Acumular el error cuadrático
                error_global += e_p ** 2
            # Se multiplica por 1/2 para obtener el error cuadrático medio
            error_global /= len(X)
            # Guardamos el error de esta época en nuestra lista
            self.errores.append(error_global)
            # MOSTRAR ÚNICAMENTE EL ERROR GLOBAL DE LA ITERACIÓN
            print(f"Iteración {epoch + 1} - Error global: {round(error_global, 6)}")
            # Condición de paro 1: error suficientemente pequeño
            if error_global < self.error_min:
                print(f"\nEntrenamiento detenido en época {epoch + 1}: error < {self.error_min}")
                break
            # Condición de paro 2: convergencia (el error ya no disminuye)
            if abs(prev_error - error_global) < self.tol:
                print(f"\nEntrenamiento detenido en época {epoch + 1}: convergencia alcanzada.")
                break
            prev_error = error_global
            epoch += 1
        print("-" * 50)
        print("Error global final:", round(error_global, 6))

    def plot_error(self):
        if not self.errores:
            return
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(self.errores) + 1), self.errores, marker='o',
                 linestyle='-', color='b', markersize=4, linewidth=1.0)
        plt.title('Error Global durante el Entrenamiento')
        plt.xlabel('Época (Iteración)')
        plt.ylabel('Error Cuadrático Medio (MSE)')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.show()

    def predict(self, x):
        """
        Evalúa una entrada usando la red ya entrenada.
        """
        x_ext = np.insert(x, 0, 1)
        y = np.dot(self.w, x_ext)
        # Función de decisión ORIGINAL intocable (y >= 0)
        if y >= 0:
            clase = self.clase_alta
        else:
            clase = self.clase_baja
        return y, clase

# =====================================================================
# NUEVAS FUNCIONES PARA EL MANEJO DE IMÁGENES Y REPORTE
# =====================================================================

def preparar_imagen(ruta_imagen):
    """Lee una imagen .png, asegura que sea 13x13 y la convierte a vector de 169."""
    img = Image.open(ruta_imagen).convert('L')
    matriz = np.array(img)
    # Convertir a 1 y -1
    vector = np.where(matriz < 128, 1, -1)
    return vector.flatten()

def cargar_carpeta(ruta_carpeta, etiqueta_clase):
    """Carga todas las imágenes de una carpeta y les asigna su etiqueta."""
    X = []
    y = []
    if not os.path.exists(ruta_carpeta):
        raise FileNotFoundError(f"No se encontró la carpeta: {ruta_carpeta}")
    for archivo in os.listdir(ruta_carpeta):
        if archivo.endswith(".png"):
            ruta_completa = os.path.join(ruta_carpeta, archivo)
            vector = preparar_imagen(ruta_completa)
            X.append(vector)
            y.append(etiqueta_clase)
    return X, y

def cargar_dataset_completo(ruta_base):
    """Carga el dataset divido en entrenamiento y prueba para las dos clases."""
    print("Cargando imágenes del dataset...")
    # Rutas de entrenamiento
    ruta_train_c1 = os.path.join(ruta_base, "entrenamiento", "clase_1")
    ruta_train_c2 = os.path.join(ruta_base, "entrenamiento", "clase_2")
    # Rutas de prueba
    ruta_test_c1 = os.path.join(ruta_base, "prueba", "clase_1")
    ruta_test_c2 = os.path.join(ruta_base, "prueba", "clase_2")
    # Cargar Entrenamiento (Etiquetas 1 y -1)
    X_train_1, y_train_1 = cargar_carpeta(ruta_train_c1, 1)
    X_train_2, y_train_2 = cargar_carpeta(ruta_train_c2, -1)
    X_train = np.array(X_train_1 + X_train_2)
    y_train = np.array(y_train_1 + y_train_2)
    # Cargar Prueba (Etiquetas 1 y -1)
    X_test_1, y_test_1 = cargar_carpeta(ruta_test_c1, 1)
    X_test_2, y_test_2 = cargar_carpeta(ruta_test_c2, -1)
    X_test = np.array(X_test_1 + X_test_2)
    y_test = np.array(y_test_1 + y_test_2)
    return X_train, y_train, X_test, y_test

def evaluar_rendimiento(adaline, X, y, nombre_fase):
    """Calcula el % de reconocimiento evaluando un conjunto de datos."""
    correctos = 0
    total = len(X)
    for i in range(total):
        _, clase_predicha = adaline.predict(X[i])
        if clase_predicha == y[i]:
            correctos += 1
    porcentaje = (correctos / total) * 100
    print(f"% de reconocimiento en fase de {nombre_fase}: {porcentaje}% ({correctos}/{total} patrones correctos)")
    return porcentaje

# =====================================================================
# FUNCIÓN PRINCIPAL
# =====================================================================
def main():
    print("=== RED NEURONAL ADALINE - REPORTE DE IMÁGENES ===")
    # 1. INDICA LA RUTA DONDE ESTÁN TUS CARPETAS GENERADAS
    ruta_dataset = r"/home/aldirris/Escritorio/Adaline"
    # Cargar los datos
    X_train, y_train, X_test, y_test = cargar_dataset_completo(ruta_dataset)
    n_inputs = len(X_train[0])  # Debería ser 169
    print(f"Patrones de entrenamiento cargados: {len(X_train)}")
    print(f"Patrones de prueba cargados: {len(X_test)}")
    print(f"Tamaño de entrada de cada patrón: {n_inputs}")
    # 2. PARÁMETROS DE ENTRENAMIENTO (Aquí vas a probar tus 3 alfas)
    alpha = float(input("\nIngrese la tasa de aprendizaje (alpha): "))
    error_min = float(input("Ingrese el error mínimo aceptable: "))
    max_epochs = int(input("Ingrese el número máximo de iteraciones: "))
    # Crear la red ADALINE
    adaline = Adaline(n_inputs=n_inputs, alpha=alpha, error_min=error_min, max_epochs=max_epochs)
    # Entrenar la red solo con los datos de entrenamiento
    adaline.train(X_train, y_train)
    # Mostrar la gráfica
    print("\nGenerando gráfica de error...")
    adaline.plot_error()
    # 3. REPORTE DE RESULTADOS (Las métricas que te pide la práctica)
    print("\n" + "=" * 50)
    print("RENDIMIENTO DE LA RED")
    print("=" * 50)
    # Evaluar la fase de entrenamiento
    evaluar_rendimiento(adaline, X_train, y_train, "ENTRENAMIENTO")
    # Evaluar la fase de prueba (imágenes que la red nunca ha visto)
    evaluar_rendimiento(adaline, X_test, y_test, "PRUEBA")
    print("\nEtiquetas utilizadas:")
    print(f"Clase 1: {adaline.clase_alta}")
    print(f"Clase 2: {adaline.clase_baja}")

if __name__ == "__main__":
    main()