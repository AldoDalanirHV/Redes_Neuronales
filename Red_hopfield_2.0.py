def ingresar_vector(tamaño, numero_vector):
    """ingresar un conjunto desde la consola"""
    print(f"\nIngrese los {tamaño} elementos del vector {numero_vector} (1 o -1):")
    vector = []
    for i in range(tamaño):
        while True:
            try:
                elemento = int(input(f"Elemento {i + 1}: "))
                if elemento == 1 or elemento == -1:
                    vector.append(elemento)
                    break
                else:
                    print("Error: Solo se permiten valores 1 o -1")
            except ValueError:
                print("Error: Ingrese un numero entero (1 o -1)")
    return vector
def ingresar_vector_prueba():
    """Función para ingresar el vector de prueba"""
    print(f"\nIngrese el vector de prueba (tamaño {tamaño}, valores 1 o -1):")
    vector = []
    for i in range(tamaño):
        while True:
            try:
                elemento = int(input(f"Elemento {i + 1}: "))
                if elemento == 1 or elemento == -1:
                    vector.append(elemento)
                    break
                else:
                    print("Error: Solo se permiten valores 1 o -1")
            except ValueError:
                print("Error: Ingrese un numero entero (1 o -1)")
    return vector

# iniciar
print("----RED NEURONAL HOPFIELD -----")
print("parametros de la red")
# ingresar tamaño de los vectores
while True:
    try:
        tamaño = int(input("\nIngrese el tamaño(N) de los conjuntos: "))
        if tamaño > 0:
            break
        else:
            print("Error: El tamaño debe ser mayor a 0")
    except ValueError:
        print("Error: Ingrese un numero entero válido")

# ingresar numero de vectores a almacenar
while True:
    try:
        num_vectores = int(input("Ingrese el numero de conjuntos(M) a almacenar: "))
        if num_vectores > 0:
            break
        else:
            print("Error: El numero de conjuntos debe ser mayor a 0")
    except ValueError:
        print("Error: Ingrese un numero entero valido")

# Ingresar los vectores
vectores = []
for i in range(num_vectores):
    vector = ingresar_vector(tamaño, i + 1) # llamaos a la funcion
    vectores.append(vector)
    print(f"Vector {i + 1}: {vector}")

# Calcular matriz de pesos W
print(f"\n=== CÁLCULO DE LA MATRIZ DE PESOS ===")
N = tamaño
W = [[0 for _ in range(N)] for _ in range(N)]  # crear una matriz en 0
# calcular los pesos w usando los conjuntos
for i in range(N):
    for j in range(N):
        if i == j:
            W[i][j] = 0  # i=j
        else:
            # Sumar las contribuciones de todos los vectores
            suma = 0
            for vector in vectores:
                suma += vector[i] * vector[j]
            W[i][j] = (1 / N) * suma
# Mostrar matriz de pesos
print("\nMatriz de pesos W:")
for i in range(len(W)):
    print()
    for j in range(len(W)):
        print(round(W[i][j], 3), end='   ')
print("\n")
#hacer pruebas con los cionjuntos existentes o crear unos nuevos
while True:
    print("\nOpciones para hacer las pruebas:")
    print("1. probar con uno de los vectores almacenados")
    print("2. ingresar un nuevo vector de prueba")
    print("3. salir")
    opcion = input("seleccione una opcion: ")
    if opcion == "3":
        print("hasta luego")
        break
    elif opcion == "1":
        print("\nvectores almacenados:")
        for i, vector in enumerate(vectores):
            print(f"{i + 1}. {vector}")
        while True:
            try:
                seleccion = int(input("seleccione el vector a probar: "))
                if 1 <= seleccion <= len(vectores):
                    u = vectores[seleccion - 1].copy()
                    break
                else:
                    print("seleccion invalida")
            except ValueError:
                print("ingrese un numero valido")
    elif opcion == "2":
        u = ingresar_vector_prueba()
    else:
        print("opcion invalida")
        continue

    # procesar el vector seleccionado
    print(f"\nprobando con el conjunto: {u}")
    # Iteración 0
    Y = [1 if x >= 0 else -1 for x in u]  # f_h aplicada al vector inicial
    print("\n--- Iteración 0 ---")
    print(f"U(0) = {u}")
    print(f"Y(0) = {Y}")
    converge = False
    cont = 0
    max_iter = 10
    while not converge and cont < max_iter:
        cont += 1
        U = []  # entradas netas de la iteración
        Y_new = []  # salidas después de aplicar f_h
        for i in range(len(u)):
            net_input = sum(W[i][j] * Y[j] for j in range(len(u)))
            U.append(round(net_input, 3))
            Y_new.append(1 if net_input >= 0 else -1)
        print(f"\n--- Iteracion {cont} ---")
        print(f"U({cont}) = {U}")
        print(f"Y({cont}) = {Y_new}")
        if Y_new == Y:
            converge = True
            print(f'los conjuntos {Y_new} == {Y} CONVERGEN')
        else:
            Y = Y_new.copy()
    print(f"\nresultado despues de {cont} iteraciones:")
    print(f"SALIDA: {Y}")
    # verificar si reconoce los patrones almacenados
    print("\nverificacion con patrones almacenados:")
    for i, vector_almacenado in enumerate(vectores):
        if Y == vector_almacenado:
            print(f"Converge y asocia con el conjunto {i + 1}: {vector_almacenado}")
            break
    else:
        print("No convergio con ninguno de los conjuntos")
        print("conjuntos almacenados:")
        for i, vector in enumerate(vectores):
            print(f"  conjunto {i + 1}: {vector}")
    # mostrar informacion de energia (opcional)
    print("\n" + "=" * 50)