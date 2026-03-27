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
    # 1. Configuración de Entradas
    try:
        n_tam_entrada = int(input("Ingresa el tamaño de los vectores de entradas, neuromas: "))
    except ValueError:
        print("Error: Ingresa un numero entero.")
        return
    # 2. Inicialización de Pesos (Aleatorios)
    # Generamos n + 1 pesos, para incluir el bias w0
    pesos = [random.uniform(-5, 5) for _ in range(n_tam_entrada + 1)]

    print(f"\n[INICIALIZACIÓN] Matriz de pesos con {len(pesos)} valores aleatorios pequeños")
    print(f"Pesos iniciales: {[round(w, 4) for w in pesos]}")

    # 3. Ingreso de Datos de Entrenamiento
    vectores_entrada = []
    try:
        n_vectores = int(input("\nIngresa el numero de vectores de entrada a entrenar: "))
        print("-" * 50)
        for i in range(n_vectores):
            print(f"Entrada #{i + 1}:")
            # Agregamos el BIAS (x0 = 1.0) automáticamente al principio
            valores_entrada = [1.0]
            for j in range(n_tam_entrada):
                val = float(input(f"  - Valor entrada x{j + 1}: "))
                valores_entrada.append(val)
            # ADALINE funciona mejor con salidas -1 y 1, pero aceptaremos lo que ponga el usuario
            salida_esperada = float(input("Salida esperada : "))
            vectores_entrada.append({'inputs': valores_entrada, 'target': salida_esperada})
            print(f"--> Vector registrado: {valores_entrada} | Target: {salida_esperada}")
            print("-" * 20)
    except ValueError:
        print("Error en el ingreso de datos")
        return

    # --- DETECCIÓN AUTOMÁTICA DEL TIPO DE SALIDA ---
    es_modo_binario = determinar_tipo_activacion(vectores_entrada)
    nombre_modo = "BINARIA (0, 1)" if es_modo_binario else "BIPOLAR (-1, 1)"

    # 4. Parámetros de Entrenamiento, sin limite de epocas hasta alcanzar el error esperado ó el limite seguro de iteraciones
    try:
        alfa = float(input("\nIngresa tasa de aprendizaje: "))
        # En lugar de épocas, pedimos la tolerancia al error que queremos
        error_tolerado = float(input("Ingresa la Tolerancia de Error (MSE) para detenerse: "))
        # Ponemos un límite de seguridad muy alto para evitar bucles infinitos si no converge
        limite_de_seguridad = 80000
    except ValueError:
        print("Entrada invalida.")
        return
    print("\n" + "=" * 30)
    print(" INICIO DE CALCULOS ADALINE")
    print("=" * 30)

    iteracion = 0
    while iteracion < limite_de_seguridad:
        iteracion += 1
        print(f"\n>>> EPOCA {iteracion} <<<")
        sum_cuadratica_error = 0.0
        # Recorremos cada ejemplo de entrenamiento
        for idx, sample in enumerate(vectores_entrada):
            inputs = sample['inputs']
            salida_esperada = sample['target']
            print(f"\n  [Muestra #{idx + 1}] Entradas: {inputs} | Esperado: {salida_esperada}")
            print(f"  Pesos actuales: {[round(w, 4) for w in pesos]}")
            # 1. Calcular Entrada Neta (Suma Ponderada)
            net_input = 0.0
            calculation_steps = []
            for i in range(len(pesos)):
                val = inputs[i] * pesos[i]
                net_input += val
                calculation_steps.append(f"({inputs[i]}*{pesos[i]:.3f})")
            formula_str = " + ".join(calculation_steps)
            print(f"  Sumatoria (z): {formula_str} = {net_input:.4f}")
            # En Adaline, la activación para entrenar es la identidad (linear)
            output = net_input
            # 2. Calcular Error (Target - Output Real)
            error = salida_esperada - output
            print(f"  Error (y - z): {salida_esperada} - {net_input:.4f} = {error:.4f}")
            # Acumulamos el error al cuadrado para calcular el MSE después
            sum_cuadratica_error += error ** 2
            # 3. Actualización de Pesos (Regla Delta de Adaline)
            if error != 0:
                print(f"  -> Ajustando pesos ...")

                for i in range(len(pesos)):
                    w_old = pesos[i]
                    # Fórmula: w = w + eta * error * x
                    delta = alfa * error * inputs[i]
                    pesos[i] += delta
                    print(
                        f"    w{i} nuevo = {w_old:.4f} + ({alfa} * {error:.4f} * {inputs[i]}) = {pesos[i]:.4f}")
            else:
                print("  -> Error cero exacto. No se ajustan pesos.")
        # --- Fin de la época ---
        # Calcular el Error Cuadrático Medio (MSE) de esta época
        mse = sum_cuadratica_error / n_vectores
        print(f"\n*** FIN DE Iteracion {iteracion} | Error Medio (MSE): {mse:.6f} ***")
        # Criterio de Parada
        if mse <= error_tolerado:
            print(f"\n[EXITO] El error ({mse:.6f}) es menor a la tolerancia ({error_tolerado}).")
            print(f"-> Convergencia alcanzada en la iteracion {iteracion}")
            break
        else:
            print(f"-> El error aun es alto (> {error_tolerado}). Continuando...")
    # Si sale por seguridad
    if iteracion == limite_de_seguridad:
        print(
            "\nSe alcanzo el límite de seguridad de iteraciones. Puede que la tasa de aprendizaje sea muy alta.")
    # IMPRESION DE RESULTADOS FINAL
    print("\n" + "=" * 60)
    print(" RESULTADOS FINALES")
    print("=" * 60)
    print(f"MATRIZ DE PESOS FINAL: {[round(w, 4) for w in pesos]}")

    correct_count = 0
    print(f"\n{'Bias':<5} {'Entradas':<15} {'Esperado':<10} {'Calculado(z)':<15} {'Prediccion':<10} {'Estado'}")
    print("-" * 80)
    for sample in vectores_entrada:
        # Calculamos la salida final
        net_input = sum(sample['inputs'][i] * pesos[i] for i in range(len(pesos)))
        # 2. APLICAMOS LA FUNCIÓN DE TRANSFERENCIA SEGÚN EL MODO DETECTADO
        prediction = funcion_transferencia(net_input, es_modo_binario)
        match = prediction == sample['target']
        status = "CORRECTO" if match else "FALLO"
        if match: correct_count += 1
        inputs_str = str(sample['inputs'][1:])  # Mostramos sin el bias para limpieza visual
        print(f"{1:<5} {inputs_str:<15} {sample['target']:<10} {net_input:<15.4f} {prediction:<10} {status}")
    accuracy = (correct_count / n_vectores) * 100
    print(f"\n>> Porcentaje de aprendizaje: {accuracy:.2f}%")
    print(f">> Error cuadratico medio Final: {mse:.6f}")

if __name__ == "__main__":
    main()