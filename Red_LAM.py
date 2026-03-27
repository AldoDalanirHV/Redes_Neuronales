import numpy as np

def ingresar_vector(tamaño, tipo_vector, num_asociacion):
    print(f"\nAsociación #{num_asociacion} - Ingrese el vector de {tipo_vector} (tamaño {tamaño}, valores 0 o 1):")
    vector = []
    for i in range(tamaño):
        while True:
            try:
                elemento = int(input(f" Elemento {i + 1}: "))
                if elemento not in [0, 1]:
                    print("Error: Solo se permiten valores 0 o 1.")
                else:
                    vector.append(elemento)
                    break
            except ValueError:
                print("Error: Ingrese un número entero valido.")
    return np.array(vector, dtype=int)

#CONFIG DE LA RED enuronal
print("-" * 5 + " RED LAM " + "-" * 5)
print(f'''El programa reconoce entre heteroasociativa o autoasociativa dependiendo del tamaño de los vectores tanto
        de entrada como de salida''')
# Tamaños de entradas y salidas qu eingresamos
while True:
    try:
        tamano_entrada = int(input("\nIngrese el tamaño de los vectores de ENTRADA (X): "))
        tamano_salida = int(input("Ingrese el tamaño de los vectores de SALIDA (Y): "))
        if tamano_entrada > 0 and tamano_salida > 0:
            break
    except ValueError:
        print("Error: Ingrese un número entero valido.")
# nuemor de asociaciones
while True:
    try:
        num_asociaciones = int(input("Ingrese el numero de pares de vectores (0s y 1s) a asociar: "))
        if num_asociaciones > 0:
            break
    except ValueError:
        print("Error: Ingrese un numero entero valido.")
# Ingreso de asociaciones
asociaciones = []
for i in range(num_asociaciones):
    x = ingresar_vector(tamano_entrada, "entrada X", i + 1)
    y = ingresar_vector(tamano_salida, "salida Y", i + 1)
    asociaciones.append((x, y))
    print(f"-> Asociacion {i + 1} guardada: X={x}, Y={y}")

# --- CALCULO DE MATRIZ DE PESOS ---
print("\n"  + " CALCULO DE PESOS Y BIAS " )
W = np.zeros((tamano_salida, tamano_entrada), dtype=int)  # Cambiado a (salida x entrada)
# Regla: w_ij += (2*x_i - 1)*(2*y_j - 1) pero con traspuesta
for x, y in asociaciones:
    x_bipolar = 2 * x - 1
    y_bipolar = 2 * y - 1
    if tamano_entrada == tamano_salida:
        for j in range(tamano_salida):  # j recorre salidas (filas)
            for i in range(tamano_entrada):  # i recorre entradas (columnas)
                W[i, j] += x_bipolar[i] * y_bipolar[j] #No se aplica la traspuesta
    else: # Para heteroasociativa: W = Y^T • X
        for j in range(tamano_salida):  # j recorre salidas (filas)
            for i in range(tamano_entrada):  # i recorre entradas (columnas)
                W[j, i] += y_bipolar[j] * x_bipolar[i]  # Traspuesta aplicada
tipo= f'''El tamaño de los vectores de salida y entrada es el mismo asi que es una red:
   ----LAM Auto-asociativa----'''\
    if tamano_entrada == tamano_salida else f'''
    El tamaño de los vectores de salida y entrada es diferentes asi que es una red
   ----LAM Hetero-asociativa----
'''
print(f'{tipo}')
print(W)
# Formula del Bias: b_j = -1/2 * sum(W[j,i] sobre i) para cada neurona de salida j
bias = np.array([-0.5 * np.sum(W[j, :]) for j in range(tamano_salida)], dtype=float)
print("\nVector de Bias:")
print(bias)

while True:
    print("\nOpciones:")
    print("1. Probar un vector ingresado previamente")
    #print("2. Ingresar un nuevo vector de prueba")
    print("2. Mostrar Matriz de Pesos y Bias")
    print("3. Salir")
    opcion = input("Seleccione una opcion: ")

    if opcion == "3":
        print("Saliendo....")
        break
    elif opcion == "2":
        print("\nMatriz de Pesos W:")
        print(W)
        print("\nVector de Bias b:")
        print(bias)
        continue
    elif opcion == "1":
        # Elegir vector
        if opcion == "1":
            print("\nVectores ingresados previamente:")
            for idx, (x, _) in enumerate(asociaciones, start=1):
                print(f"{idx}. {x}")
            while True:
                try:
                    sel = int(input("Seleccione el numero del vector a probar: "))
                    if 1 <= sel <= len(asociaciones):
                        x_prueba = asociaciones[sel - 1][0]
                        break
                    else:
                        print("Numero invalido.")
                except ValueError:
                    print("Ingrese un numero valido.")
        else:
            print("Ingrese un numero valido.")

        # Entrada neta: net_input = W • x_prueba + bias
        net_input = np.dot(W, x_prueba) + bias
        net_input_new= np.dot(W,x_prueba) #Esta el vector sin bias
        # Funcion de transferencia para salida binaria (0,1)
        y_binaria = np.where(net_input >= 0, 1, 0)


        print("\n--- Resultados ---")
        print(f"Vector de Entrada X^T: {x_prueba}")
        print(f'EL vector Bias es: {bias}')
        print(f'Vector resultante al calcular W*x^t: {net_input_new}')
        print(f"Vector resultante mas el bias {net_input_new} + {bias} = {net_input}")
        print(f"Aplicando la funcion de transferencia al vector anterior FH tenemos que Y=  {y_binaria}")
        # Buscaamos mejor el indice del vector de entrada que estamos probando
        for idx, (x_almacenado, y_almacenado) in enumerate(asociaciones, 1):
            if np.array_equal(x_prueba, x_almacenado):
                indice_vector = idx
                break
        # Verificar si la salida coincide
        if np.array_equal(y_binaria, asociaciones[indice_vector - 1][1]):
            print(f"""
                    El vector X{indice_vector} asocia correctamente con el vector de salida Y{indice_vector}
                Ya que el vector Y{indice_vector}= {asociaciones[indice_vector - 1][1]} es IGUAL al vector resultante Y{y_binaria}""")
        else:
            print(f"""
                    El vector X{indice_vector} No asocia correctamente con su vector de salida Y{indice_vector}
                Ya que el vector Y{indice_vector}={asociaciones[indice_vector - 1][1]} es DIFERENTE al vector resultante Y={y_binaria}""")
    else:
        print("Opción invalida, intente de nuevo.")