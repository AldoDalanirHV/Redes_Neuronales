import numpy as np

def ingresar_vector(tamano, tipo_vector, num_asociacion):
    print(f"\nAsociación #{num_asociacion} - Ingrese el vector de {tipo_vector} (tamaño {tamano}, valores -1 o 1):")
    vector = []
    for i in range(tamano):
        while True:
            try:
                valor = int(input(f"  Elemento {i + 1}: "))
                if valor in (-1, 1):
                    vector.append(valor)
                    break
                else:
                    print("Solo se permiten valores -1 o 1.")
            except ValueError:
                print("Ingrese un número válido.")
    return np.array(vector, dtype=int)

def funcion_activacion(v):
    return np.where(v >= 0, 1, -1)

# ---------------- CONFIGURACIÓN ----------------
print("-" * 10 + " RED NEURONAL BAM " + "-" * 10)

tam_x = int(input("\nIngrese el tamaño de los vectores de ENTRADA (X): "))
tam_y = int(input("Ingrese el tamaño de los vectores de SALIDA (Y): "))

num_asoc = int(input("Ingrese el número de asociaciones: "))

asociaciones = []

for i in range(num_asoc):
    x = ingresar_vector(tam_x, "ENTRADA X", i + 1)
    y = ingresar_vector(tam_y, "SALIDA Y", i + 1)
    asociaciones.append((x, y))

# ---------------- MATRIZ DE PESOS ----------------
W = np.zeros((tam_x, tam_y), dtype=int)

for x, y in asociaciones:
    W += np.outer(x, y)

tipo = "AUTO-ASOCIATIVA" if tam_x == tam_y else "HETERO-ASOCIATIVA"
print(f"\nTipo de red BAM: {tipo}")

print("\nMatriz de pesos W (X → Y):")
print(W)

print("\nMatriz transpuesta W^T (Y → X):")
print(W.T)

# ---------------- MENÚ ----------------
while True:
    print("\nOpciones:")
    print("1. Probar ENTRADA → SALIDA (X → Y)")
    print("2. Probar SALIDA → ENTRADA (Y → X)")
    print("3. Mostrar matriz de pesos")
    print("4. Salir")

    opcion = input("Seleccione una opcion: ")

    # -------- X → Y --------
    if opcion == "1":
        for i, (x, _) in enumerate(asociaciones, 1):
            print(f"{i}. {x}")

        idx = int(input("Seleccione el vector X a probar: ")) - 1
        x = asociaciones[idx][0]
        y_real = asociaciones[idx][1]

        net = np.dot(x, W)
        y_calc = funcion_activacion(net)

        print("\nResultado:")
        print(f"Vector X^T{idx+1}: {x}")
        print(f"Vector resultante al calcular X * W: {net}")
        print("Aplicando la funcion de transferencia FH:")
        print(f"Vector Y calculado: {y_calc}")

        if np.array_equal(y_calc, y_real):
            print(f"\nEl vector X{idx+1} asocia correctamente con su vector de salida Y{y_real}")
        else:
            print(f"\nEl vector X{idx+1} NO asocia correctamente con su vector de salida Y{y_real}")

    # -------- Y → X --------
    elif opcion == "2":
        for i, (_, y) in enumerate(asociaciones, 1):
            print(f"{i}. {y}")

        idx = int(input("Seleccione el vector Y a probar: ")) - 1
        y = asociaciones[idx][1]
        x_real = asociaciones[idx][0]

        net = np.dot(y, W.T)
        x_calc = funcion_activacion(net)

        print("\nResultado:")
        print(f"Vector Y{idx+1}: {y}")
        print(f"Vector resultante al calcular X * W: {net}")
        print("Aplicando la funcion de transferencia FH:")
        print(f"Vector X calculado: {x_calc}")

        if np.array_equal(x_calc, x_real):
            print(f"\nEl vector Y{idx+1} asocia correctamente con su vector de entrada X{x_real}")
        else:
            print(f"\nEl vector Y{idx+1} NO asocia correctamente con su vector de entrada X{x_real}")

    # -------- MOSTRAR PESOS --------
    elif opcion == "3":
        print("\nMatriz de pesos W (X → Y):")
        print(W)

        print("\nMatriz transpuesta W^T (Y → X):")
        print(W.T)

    # -------- SALIR --------
    elif opcion == "4":
        print("Saliendo...")
        break

    else:
        print("Opción inválida.")