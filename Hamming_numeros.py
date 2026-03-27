import numpy as np
from PIL import Image
import os
import random

np.set_printoptions(precision=4, suppress=True)

# ---------------- FUNCIONES DE UTILIDAD ----------------

def cargar_imagen_como_vector(ruta_archivo):
    """
    Carga una imagen, la redimensiona a 13x13, la convierte a binario (0 y 1)
    y la aplana a un vector de 169 elementos.
    Blanco = 1, Negro = 0.
    """
    try:
        # Abrir imagen y convertir a escala de grises
        img = Image.open(ruta_archivo).convert('L')
        # Asegurar tamaño 13x13
        img = img.resize((13, 13))
        arr = np.array(img)

        # Binarizar: Si el pixel es claro (>128) es 1, si es oscuro es 0
        vector_binario = np.where(arr > 128, 1, 0)

        return vector_binario.flatten()
    except FileNotFoundError:
        return None


def imprimir_como_matriz(vector):
    """Imprime el vector lineal como una matriz 13x13 para visualización"""
    matriz = vector.reshape(13, 13)
    print("-" * 15)
    for fila in matriz:
        linea = ""
        for val in fila:
            if val == 1:
                linea += " # "  # Representa blanco/1
            else:
                linea += " . "  # Representa negro/0
        print(linea)
    print("-" * 15)


def aplicar_ruido(vector, porcentaje):
    """Invierte un porcentaje de los bits para simular ruido/suciedad"""
    v_ruido = vector.copy()
    num_cambios = int(len(vector) * porcentaje)
    indices = random.sample(range(len(vector)), num_cambios)
    for idx in indices:
        # Invertir bit: si es 1 pasa a 0, si es 0 pasa a 1
        v_ruido[idx] = 1 if v_ruido[idx] == 0 else 0
    print(f"   -> Se aplicó ruido a {num_cambios} pixeles.")
    return v_ruido


# ---------------- LÓGICA DE LA RED (CORE) -------------2---

def Funcion_tranferencia(resultante):
    # Saturation Linear (SatLin)
    vec_con_fh = []
    for x in range(len(resultante)):
        if resultante[x] > 1:
            vec_con_fh.append(1)
        elif resultante[x] >= 0 and resultante[x] <= 1:
            vec_con_fh.append(resultante[x])
        elif resultante[x] < 0:
            vec_con_fh.append(0)
    return np.array(vec_con_fh)


def capa_2(v_capa1, epsilon):
    print("\n----- CAPA 2 (MAXNET) -----")
    condicion = False
    cont_iteraciones = 1
    v_actual = v_capa1.copy()

    # Límite de iteraciones
    MAX_ITER = 100

    while not condicion:
        v_capa2 = []
        sum_total = np.sum(v_actual)

        for i in range(len(v_actual)):
            sum_otros = sum_total - v_actual[i]
            # Fórmula recurrente: a(k+1) = a(k) - epsilon * sum(otros)
            ui = v_actual[i] - epsilon * sum_otros
            v_capa2.append(ui)

        v_capa2 = Funcion_tranferencia(np.array(v_capa2))

        # Contar cuántos valores positivos quedan
        positivos = [val for val in v_capa2 if val > 0]

        print(f"Iteración {cont_iteraciones}: {len(positivos)} neuronas activas.")

        if len(positivos) <= 1:  # Convergencia
            condicion = True
            return np.array(v_capa2)

        if cont_iteraciones >= MAX_ITER:
            print("Límite de iteraciones alcanzado sin convergencia única.")
            return np.array(v_capa2)

        v_actual = v_capa2.copy()
        cont_iteraciones += 1

    return v_actual


# ---------------- CONFIGURACIÓN Y CARGA ----------------
print("\n=== RED DE HAMMING CON IMÁGENES (13x13) ===")

# --- [MODIFICACIÓN] CONFIGURACIÓN DE RUTA ---
# Escribe aquí la ruta donde tienes las imágenes.
# IMPORTANTE:
# 1. Usa barras normales "/" en lugar de invertidas "\", o usa doble barra "\\".
# 2. Asegúrate de poner una barra al final.
# Ejemplo: "C:/Usuarios/Juan/Escritorio/RedHamming/"

RUTA_IMAGENES = "/home/aldirris/PycharmProjects/PythonProject/Redes_Neuronales/Numeros_Redes_Neuronales"  # <--- CAMBIA ESTO. "./" significa la misma carpeta donde está el script.


# 1. Cargar Patrones (Memorias)
# Usamos os.path.join para unir la ruta con el nombre del archivo de forma segura
nombres_archivos = [os.path.join(RUTA_IMAGENES, f"numero_{i}.png") for i in range(10)]

patrones = []
etiquetas = []

print(f"Buscando imágenes en: {os.path.abspath(RUTA_IMAGENES)}")
print("Cargando patrones...")

for i, ruta_completa in enumerate(nombres_archivos):
    vec = cargar_imagen_como_vector(ruta_completa)
    if vec is not None:
        patrones.append(vec)
        etiquetas.append(i)  # Guardamos que este patrón corresponde al número i
        print(f"  [OK] Cargado numero_{i}.png")
    else:
        print(f"  [ERROR] No se encontró: {ruta_completa}")

if not patrones:
    print("\nERROR CRÍTICO: No se cargó ninguna imagen.")
    print("Por favor verifica:")
    print("1. Que la variable RUTA_IMAGENES sea correcta.")
    print("2. Que las imágenes se llamen 'numero_0.png', etc.")
    exit()

patrones = np.array(patrones)
num_patrones = len(patrones)
tam_vector = 169  # 13x13

# ---------------- MATRIZ DE PESOS ----------------
# W_ij = x_ij / 2
W = patrones / 2.0
# Bias = n / 2
bias = np.full(num_patrones, tam_vector / 2.0)

# Epsilon
if num_patrones > 1:
    epsilon = 1 / (num_patrones - 1)
else:
    epsilon = 0

print(f"\nConfiguración:")
print(f"  Tamaño vector entrada: {tam_vector} pixeles")
print(f"  Patrones aprendidos: {num_patrones}")
print(f"  Epsilon (ε): {epsilon:.4f}")

# ---------------- MENÚ PRINCIPAL ----------------
while True:
    print("\n" + "=" * 40)
    print(" MENÚ DE PRUEBAS")
    print("=" * 40)
    print("1. Probar un número limpio (0-9)")
    print("2. Probar un número CON RUIDO (simular dibujo imperfecto)")
    print("3. Ver patrones almacenados (Visualmente)")
    print("4. Salir")

    opcion = input("Seleccione una opción: ")

    if opcion == "1" or opcion == "2":
        try:
            idx_prueba = int(input(f"¿Qué número imagen desea usar de base ({etiquetas})?: "))
            if idx_prueba not in etiquetas:
                print("Ese número no fue cargado en la memoria.")
                continue

            # Buscar el vector base correspondiente al número elegido
            indice_real = etiquetas.index(idx_prueba)
            vector_entrada = patrones[indice_real].copy()

            # Si eligió opción 2, aplicamos ruido
            if opcion == "2":
                nivel = float(input("Ingrese nivel de ruido (0.1 = 10%, 0.3 = 30%): "))
                print("\nVector original (Visual):")
                imprimir_como_matriz(vector_entrada)
                vector_entrada = aplicar_ruido(vector_entrada, nivel)
                print("\nVector con ruido (Entrada a la red):")
                imprimir_como_matriz(vector_entrada)
            else:
                print("\nVector de entrada (Limpio):")
                imprimir_como_matriz(vector_entrada)

            # --- EJECUCIÓN DE LA RED ---

            # CAPA 1: Feedforward
            red_neu = np.dot(W, vector_entrada)
            con_bias = red_neu + bias

            # Normalización
            resultante = con_bias / tam_vector

            salida_capa1 = Funcion_tranferencia(resultante)

            print("\n--- SALIDA CAPA 1 (Similitud inicial) ---")
            for k, val in enumerate(salida_capa1):
                print(f"  Neurona {etiquetas[k]}: {val:.4f}")

            # CAPA 2: Competencia (MAXNET)
            salida_final = capa_2(salida_capa1, epsilon)

            # GANADOR
            ganador_idx = np.argmax(salida_final)
            valor_ganador = salida_final[ganador_idx]

            print("\n" + "*" * 30)
            if valor_ganador > 0:
                numero_reconocido = etiquetas[ganador_idx]
                print(f" RESULTADO: La red reconoce el NUMERO {numero_reconocido}")
                print("*" * 30)
            else:
                print(" RESULTADO: La red no pudo decidir (Empate o silencio).")
                print("*" * 30)

        except ValueError:
            print("Entrada inválida.")

    elif opcion == "3":
        for k, p in enumerate(patrones):
            print(f"\nPatrón almacenado: Numero {etiquetas[k]}")
            imprimir_como_matriz(p)

    elif opcion == "4":
        break