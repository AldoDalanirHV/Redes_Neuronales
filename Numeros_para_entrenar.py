import os
import numpy as np
import matplotlib.pyplot as plt
import shutil
import random

# --- CONFIGURACIÓN ---
# Detecta la ruta de tu usuario automáticamente
ruta_usuario = os.path.expanduser("~")

# Intenta detectar si existe "Escritorio" o "Desktop"
if os.path.exists(os.path.join(ruta_usuario, "Escritorio")):
    ruta_escritorio = os.path.join(ruta_usuario, "Escritorio")
else:
    ruta_escritorio = os.path.join(ruta_usuario, "Desktop")

# Nombre de la carpeta final
nombre_carpeta = "dataset_numeros"

# Ruta completa final
OUTPUT_DIR = os.path.join(ruta_escritorio, nombre_carpeta)
IMG_SIZE = (13, 13)

# Definir patrones base 13x13 (0 = negro/fondo, 1 = blanco/dibujo)
patrones_str = {
    0: [
        "  #########  ", " ########### ", "###       ###", "###       ###",
        "###       ###", "###       ###", "###       ###", "###       ###",
        "###       ###", "###       ###", "###       ###", " ########### ", "  #########  "
    ],
    1: [
        "     ###     ", "    ####     ", "   #####     ", "  ######     ",
        "     ###     ", "     ###     ", "     ###     ", "     ###     ",
        "     ###     ", "     ###     ", "     ###     ", " ########### ", " ########### "
    ],
    2: [
        " ########### ", "#############", "###       ###", "          ###",
        "          ###", "        #### ", "      ####   ", "    ####     ",
        "  ####       ", "###          ", "###          ", "#############", "#############"
    ],
    3: [
        " ########### ", "#############", "          ###", "          ###",
        "       ##### ", "     ######  ", "       ##### ", "          ###",
        "          ###", "          ###", "###       ###", "#############", " ########### "
    ],
    4: [
        "      ###    ", "     ####    ", "    #####    ", "   ### ##    ",
        "  ###  ##    ", " ###   ##    ", "###    ##    ", "#############",
        "#############", "       ##    ", "       ##    ", "       ##    ", "       ##    "
    ],
    5: [
        "#############", "#############", "###          ", "###          ",
        "###          ", "############ ", "############ ", "          ###",
        "          ###", "          ###", "###       ###", "#############", " ########### "
    ],
    6: [
        "   ########  ", "  #########  ", " ###         ", " ###         ",
        " ###         ", " ########### ", "#############", "###       ###",
        "###       ###", "###       ###", "###       ###", "#############", " ########### "
    ],
    7: [
        "#############", "#############", "###       ###", "          ###",
        "         ### ", "        ###  ", "       ###   ", "      ###    ",
        "     ###     ", "    ###      ", "    ###      ", "    ###      ", "    ###      "
    ],
    8: [
        " ########### ", "#############", "###       ###", "###       ###",
        " ###     ### ", "  #########  ", " ########### ", "###       ###",
        "###       ###", "###       ###", "###       ###", "#############", " ########### "
    ],
    9: [
        " ########### ", "#############", "###       ###", "###       ###",
        "###       ###", "###       ###", "#############", " ########### ",
        "         ### ", "         ### ", "         ### ", "  #########  ", "   ########  "
    ]
}


def str_to_matrix(lista_str):
    """Convierte la lista de strings en matriz numpy"""
    matriz = []
    for fila in lista_str:
        # Asegurar longitud 13
        fila = fila.ljust(13)[:13]
        fila_num = [1.0 if c == '#' else 0.0 for c in fila]
        matriz.append(fila_num)
    return np.array(matriz)


def aplicar_ruido(matriz, probabilidad):
    """Invierte bits con probabilidad dada"""
    ruido = matriz.copy()
    mascara = np.random.rand(*matriz.shape) < probabilidad
    # Invertir donde la máscara es True (0->1, 1->0)
    ruido[mascara] = 1 - ruido[mascara]
    return ruido


def guardar_imagen(matriz, ruta):
    """Guarda la matriz como imagen PNG en escala de grises"""
    # Invertir colores para visualización correcta: 0 (negro) a 1 (blanco)
    plt.imsave(ruta, matriz, cmap='gray', vmin=0, vmax=1)


# --- LIMPIEZA Y CREACIÓN DE DIRECTORIOS ---
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

estructuras = ['entrenamiento', 'prueba']

print(f"Generando dataset en: {OUTPUT_DIR}")

for split in estructuras:
    for i in range(10):
        # Crear carpeta: dataset_numeros/entrenamiento/0, etc.
        dir_path = os.path.join(OUTPUT_DIR, split, str(i))
        os.makedirs(dir_path, exist_ok=True)

        base = str_to_matrix(patrones_str[i])

        if split == 'entrenamiento':
            # --- ENTRENAMIENTO (5 imágenes) ---

            # 1. Normal (0% ruido)
            guardar_imagen(base, f"{dir_path}/base.png")

            # 2. Poco ruido (10%)
            img_ruido_bajo = aplicar_ruido(base, 0.0)
            guardar_imagen(img_ruido_bajo, f"{dir_path}/base_2.png")

            # 3. Ruido Alto A (20-80%)
            p_alto1 = random.uniform(0.0, 0.0)
            img_ruido_alto1 = aplicar_ruido(base, p_alto1)
            guardar_imagen(img_ruido_alto1, f"{dir_path}/base_3.png") # {int(p_alto1 * 100)}.png")

            # 4. Ruido Alto B (20-80%)
            p_alto2 = random.uniform(0.10, 0.20)
            img_ruido_alto2 = aplicar_ruido(base, p_alto2)
            guardar_imagen(img_ruido_alto2, f"{dir_path}/ruido_var_{int(p_alto2 * 100)}_b.png")

            # 5. Extra (20-80%) - Para completar las 5 imágenes solicitadas
            # Usamos otro rango dinámico para asegurar variedad
            p_extra = random.uniform(0.20, 0.30)
            img_extra = aplicar_ruido(base, p_extra)
            guardar_imagen(img_extra, f"{dir_path}/ruido_var_{int(p_extra * 100)}_extra.png")

        else:
            # --- PRUEBA (2 imágenes) ---

            # 1. Poco ruido (20%)
            guardar_imagen(aplicar_ruido(base, 0.10), f"{dir_path}/test_ruido_10.png")

            # 2. Más ruido (80%)
            guardar_imagen(aplicar_ruido(base, 0.20), f"{dir_path}/test_ruido_20.png")

print("Dataset generado exitosamente.")