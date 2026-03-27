import random


def determinar_tipo_activacion(datos):
    """
    Revisa los targets para ver si usamos lógica Binaria (0, 1) o Bipolar (-1, 1)
    """
    for vector in datos:
        if vector['target'] == 0:
            return True  # Es Binario (usar 0 y 1)
    return False  # Es Bipolar (usar -1 y 1)

def funcion_transferencia(net_input, es_binario):
    """
    Aplica la función escalón correcta según el modo detectado.
    """
    if es_binario:
        # Si es binario: >= 0 es 1, menor es 0
        return 1 if net_input >= 0 else 0
    else:
        # Si es bipolar: >= 0 es 1, menor es -1
        return 1 if net_input >= 0 else -1


def main():
    print("      RED NEURONAL ADALINE (Aprendizaje Lineal Adaptativo)")
    print("      (Con detección automática de salidas Binarias/Bipolares)")

    # 1. Configuración de Entradas
    try:
        n_tam_entrada = int(input("Ingresa el tamaño de los vectores de entradas (sin bias): "))
    except ValueError:
        print("Error: Ingresa un numero entero.")
        return

    # 2. Inicialización de Pesos (Aleatorios)
    pesos = [random.uniform(-5, 5) for _ in range(n_tam_entrada + 1)]

    print(f"\n[INICIALIZACIÓN] Matriz de pesos con {len(pesos)} valores aleatorios")
    print(f"Pesos iniciales: {[round(w, 4) for w in pesos]}")

    # 3. Ingreso de Datos de Entrenamiento
    vectores_entrada = []
    try:
        n_vectores = int(input("\nIngresa el numero de vectores de entrada a entrenar: "))
        print("-" * 50)
        for i in range(n_vectores):
            print(f"Entrada #{i + 1}:")
            # Agregamos el BIAS (x0 = 1.0) automáticamente
            valores_entrada = [1.0]
            for j in range(n_tam_entrada):
                val = float(input(f"  - Valor entrada x{j + 1}: "))
                valores_entrada.append(val)

            salida_esperada = float(input("Salida esperada (Target): "))
            vectores_entrada.append({'inputs': valores_entrada, 'target': salida_esperada})
            print(f"--> Vector registrado. Target: {salida_esperada}")
            print("-" * 20)
    except ValueError:
        print("Error en el ingreso de datos")
        return

    # --- DETECCIÓN AUTOMÁTICA DEL TIPO DE SALIDA ---
    es_modo_binario = determinar_tipo_activacion(vectores_entrada)
    nombre_modo = "BINARIA (0, 1)" if es_modo_binario else "BIPOLAR (-1, 1)"
    print(f"\n[SISTEMA] Se han analizado los datos.")
    print(f"[SISTEMA] Modo de Transferencia detectado: {nombre_modo}")

    # 4. Parámetros de Entrenamiento
    try:
        alfa = float(input("\nIngresa tasa de aprendizaje (ej. 0.01): "))
        error_tolerado = float(input("Ingresa la Tolerancia de Error (MSE) para detenerse (ej. 0.25): "))
        limite_de_seguridad = 100000
    except ValueError:
        print("Entrada invalida.")
        return

    print("\n" + "=" * 30)
    print(" INICIO DE CALCULOS ADALINE")
    print("=" * 30)

    iteracion = 0
    while iteracion < limite_de_seguridad:
        iteracion += 1
        # print(f"\n>>> EPOCA {iteracion} <<<") # Descomentar si quieres ver el proceso
        sum_cuadratica_error = 0.0

        # Recorremos cada ejemplo de entrenamiento
        for idx, sample in enumerate(vectores_entrada):
            inputs = sample['inputs']
            salida_esperada = sample['target']

            # 1. Calcular Entrada Neta (Suma Ponderada)
            net_input = 0.0
            for i in range(len(pesos)):
                net_input += inputs[i] * pesos[i]

            # En entrenamiento Adaline, la salida es LINEAL (Identidad)
            output = net_input

            # 2. Calcular Error (Target - Output Real)
            error = salida_esperada - output

            # Acumulamos error para el MSE
            sum_cuadratica_error += error ** 2

            # 3. Actualización de Pesos
            if error != 0:
                for i in range(len(pesos)):
                    delta = alfa * error * inputs[i]
                    pesos[i] += delta

        # Calcular el Error Cuadrático Medio (MSE) de esta época
        mse = sum_cuadratica_error / n_vectores

        # Imprimimos progreso cada ciertas épocas para no saturar pantalla
        if iteracion % 100 == 0 or mse <= error_tolerado:
            print(f"Época {iteracion} | Error Medio (MSE): {mse:.6f}")

        # Criterio de Parada
        if mse <= error_tolerado:
            print(f"\n[EXITO] Convergencia alcanzada en la iteracion {iteracion}")
            break

    if iteracion == limite_de_seguridad:
        print("\n[ALERTA] Se alcanzo el límite de seguridad de iteraciones.")

    # -----------------------------
    # IMPRESION DE RESULTADOS FINAL (FASE DE PRUEBA)
    # -----------------------------
    print("\n" + "=" * 60)
    print(f" RESULTADOS FINALES ({nombre_modo})")
    print("=" * 60)
    print(f"MATRIZ DE PESOS FINAL: {[round(w, 4) for w in pesos]}")

    correct_count = 0
    print(f"\n{'Entradas (sin bias)':<20} {'Esperado':<10} {'Calculado(z)':<15} {'Prediccion':<10} {'Estado'}")
    print("-" * 80)

    for sample in vectores_entrada:
        # 1. Calculamos la salida neta (z)
        net_input = sum(sample['inputs'][i] * pesos[i] for i in range(len(pesos)))

        # 2. APLICAMOS LA FUNCIÓN DE TRANSFERENCIA SEGÚN EL MODO DETECTADO
        prediction = funcion_transferencia(net_input, es_modo_binario)

        match = prediction == sample['target']
        status = "CORRECTO" if match else "FALLO"
        if match: correct_count += 1

        inputs_str = str(sample['inputs'][1:])
        print(f"{inputs_str:<20} {sample['target']:<10} {net_input:<15.4f} {prediction:<10} {status}")

    accuracy = (correct_count / n_vectores) * 100
    print(f"\n>> Precisión: {accuracy:.2f}%")
    print(f">> MSE Final: {mse:.6f}")


if __name__ == "__main__":
    main()