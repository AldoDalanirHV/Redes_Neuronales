import numpy as np

np.set_printoptions(precision=4, suppress=True)  # TODOS LOS VECTORES CON 3 DECIMALES

def ingresar_vector(tamano, nombre, num):
    print(f"\nIngrese el vector {nombre} #{num} (tamaño {tamano}):")
    vector = []
    for i in range(tamano):
        while True:
            try:
                valor = int(input(f"  Elemento {i + 1}: "))
                if valor in (-1, 0, 1):
                    vector.append(valor)
                    break
                else:
                    print("Solo se permiten valores -1, 0 o 1.")
            except ValueError:
                print("Ingrese un numero valido.")
    return np.array(vector, dtype=int)

def Funcion_tranferencia(resultante):
    # Esta función actúa como una "Saturation Linear" (SatLin)
    print(f"APLICAMOS LA FUNCION DE TRANSFERENCIA:")
    vec_con_fh = []
    for x in range(len(resultante)):
        if resultante[x] > 1:
            vec_con_fh.append(1)
        elif resultante[x] >= 0 and resultante[x] <= 1:  # Usamos elif para mayor limpieza
            vec_con_fh.append(resultante[x])
        elif resultante[x] < 0:
            vec_con_fh.append(0)
    return np.array(vec_con_fh)

def capa_2(v_capa1):
    print("\n----- CAPA 2 -----")
    condicion = False
    cont_iteraciones = 1
    # Copia inicial para no modificar el original inmediatamente
    v_actual = v_capa1.copy()
    if cont_iteraciones != 35:  # Aumenté un poco el límite por seguridad (como en tu referencia)
        while condicion != True:
            print(f"\nIteracion {cont_iteraciones}")
            v_capa2 = []
            sum_total = np.sum(v_actual)
            for i in range(len(v_actual)):
                sum_otros = sum_total - v_actual[i]
                ui = v_actual[i] - epsilon * sum_otros
                v_capa2.append(ui)
                print(f"Neurona {i + 1}: {v_actual[i]:.2f} - {epsilon:.2f} * ({sum_otros:.2f}) = {ui:.2f}")
            v_capa2 = Funcion_tranferencia(np.array(v_capa2))
            print(f"Resultado iteracin: {np.array(v_capa2)} ")

            # Condición de alto (solo un valor positivo)
            cont_positivos = 0
            for j in range(len(v_capa2)):
                if v_capa2[j] > 0:
                    cont_positivos += 1

            if cont_positivos <= 1:  # Si queda 1 o ninguno (convergencia)
                condicion = True
                return np.array(v_capa2)
            else:
                v_actual = v_capa2.copy()  # Actualizamos para el siguiente ciclo
                cont_iteraciones += 1
                print(f"Nuevo vector --> {np.array(v_actual)}")
                if cont_iteraciones > 50:  # Evitar bucle infinito
                    print("Límite de iteraciones alcanzado.")
                    break
    else:
        print(f"NO ASOCIO CON NINGUN PATRON")
    return v_actual

# ---------------- CONFIGURACION ----------------
print( "RED DE HAMMING")
print("Tipo de red: AUTOASOCIATIVA\n")

tam = int(input("Ingrese el tamaño de los vectores: "))
num_patrones = int(input("Ingrese el número de vectores de ENTRADA: "))
num_pruebas = int(input("Ingrese el número de vectores de PRUEBA: "))

# -------- PATRONES DE ENTRADA --------
patrones = []
for i in range(num_patrones):
    x = ingresar_vector(tam, "ENTRADA", i + 1)
    patrones.append(x)

# -------- VECTORES DE PRUEBA --------
vectores_prueba = []
for i in range(num_pruebas):
    x = ingresar_vector(tam, "PRUEBA", i + 1)
    vectores_prueba.append(x)

# ---------------- MATRIZ DE PESOS ----------------
# W_ij = x_ij / 2
W = np.array(patrones, dtype=float) / 2
# Bias: n / 2 para cada neurona
bias = np.full(num_patrones, tam / 2)
# Epsilon: 1 / (n - 1)
if tam > 1:
    epsilon = 1 / (tam - 1)
else:
    epsilon = 0  # Evitar división por cero si tam es 1
print("\nMatriz de pesos W (patron / 2):")
print(W)
print("\nVector de bias b:")
print(bias)
print(f"\nValor de epsilon (ε): {epsilon}")

# ---------------- MENÚ ----------------
while True:
    print("\nOpciones:")
    print("1. Probar vector de PRUEBA → patron ganador")
    print("2. Mostrar patrones almacenados")
    print("3. Mostrar matriz de pesos, bias y epsilon")
    print("4. Salir")
    opcion = input("Seleccione una opcion: ")

    # -------- PROBAR VECTOR --------
    if opcion == "1":
        for i, v in enumerate(vectores_prueba, 1):
            print(f"{i}. {v}")

        try:
            idx = int(input("Seleccione el vector de prueba: ")) - 1
            if idx < 0 or idx >= len(vectores_prueba):
                print("indice fuera de rango.")
                continue
            x_prueba = vectores_prueba[idx]

            # CAPA 1
            red_neu = np.dot(W, x_prueba)
            print(f"\nMULTIPLICACION W * VECTOR PRUEBA: {red_neu}")

            con_bias = red_neu + bias  # Numpy maneja la suma de vectores directos mejor sin transpuesta explicita aquí
            print(f"BIAS: {bias}")
            print(f"Mas el bias: {con_bias}")
            resultante = con_bias * (1 / tam)
            print(f"Vector resultante: {resultante}")
            # Transferencia inicial
            c1_resultado = Funcion_tranferencia(resultante)
            print(f"Salida Capa 1 aplicada la funcion de transerencia FH = {c1_resultado}")
            # CAPA 2
            asociacion = capa_2(c1_resultado)
            # Identificar ganador
            ganador_idx = np.argmax(asociacion)
            if asociacion[ganador_idx] > 0:
                print(f"\n>>> El vector converge al Patron #{ganador_idx + 1}")
                print(f"    Patrón almacenado: {patrones[ganador_idx]}")
                print(f"    Vector final de la red: {asociacion}")
            else:
                print("\nNo se pudo asociar con ningún patron ó siempre empates.")
        except ValueError:
            print("Entrada no valida.")

    # -------- MOSTRAR PATRONES --------
    elif opcion == "2":
        print("\nPatrones almacenados:")
        for i, p in enumerate(patrones, 1):
            print(f"{i}. {p}")

    # -------- MOSTRAR PESOS --------
    elif opcion == "3":
        print("\nMatriz de pesos W:")
        print(W)
        print("\nVector de bias b:")
        print(bias)
        print(f"\nEpsilon (ε): {epsilon}")

    # -------- SALIR --------
    elif opcion == "4":
        print("Saliendo...")
        break
    else:
        print("Opción invalida.")