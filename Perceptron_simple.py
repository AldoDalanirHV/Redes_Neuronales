import random

# verificar entradas
def step_function(x, mode):
    if x >= 0:
        return 1
    else:
        # Aquí está la magia que arregla el problema matemático
        return 0 if mode == 'binary' else -1

# activamos si usamos 0 sino funcion en 1 y -1
def get_activation_mode(training_data):
    found_zero = False
    for row in training_data:
        if row['target'] == 0:
            found_zero = True
            break
    return 'binary' if found_zero else 'bipolar'
def main():
    print("Red neuronal Perceptron simple")
    #entradas
    try:
        n_real_inputs = int(input("Ingresa el tamaño de los vectores de entradas: "))
    except ValueError:
        print("Error: Ingresa un numero entero.")
        return
    #inicializar matriz
    weights = [random.uniform(-5, 5) for _ in range(n_real_inputs + 1)]

    print(f"\nInicializacion de matriz de pesos {len(weights)} pesos aleatorios")
    print(f"Pesos iniciales: {[round(w, 4) for w in weights]}")
    """ #CON PESOS MANUALES PARA COMPROBAR
    # 2. Inicialización de Pesos MANUALMENTE
    weights = []
    print(f"\nIngresa los {n_real_inputs + 1} pesos manualmente (Recuerda: w0 es el Bias):")
    for k in range(n_real_inputs + 1):
        try:
            w = float(input(f"Ingresa el peso w{k}: "))
            weights.append(w)
        except ValueError:
            print("Entrada no válida, se asignará 0.0")
            weights.append(0.0)

    print(f"Pesos iniciales cargados: {weights}") 
    """
    # 3. Ingreso de Datos
    training_data = []
    try:
        n_samples = int(input("\nIngresa el numero de vectores de entrada a ingresar: "))
        print("-" * 50)

        for i in range(n_samples):
            print(f"Entrada #{i + 1}:")
            row_inputs = [1.0]  # Bias
            for j in range(n_real_inputs):
                val = float(input(f"  - Valor entrada x{j + 1}: "))
                row_inputs.append(val)
            target = int(input("Salida esperada: "))
            training_data.append({'inputs': row_inputs, 'target': target})
            print(f"--> El vector es: {row_inputs} | Salida: {target}")
            print("-" * 20)

    except ValueError:
        print("Error en el ingreso de datos")
        return

    #Tipo de entrada
    activation_mode = get_activation_mode(training_data)
    # print(f"\n>>> MODO DETECTADO: {activation_mode.upper()}")
    # if activation_mode == 'binary':
    #     print(">>> Se usará: f(x) = 1 si x>=0, sino 0 (Correcto para targets con 0)")
    # else:
    #     print(">>> Se usará: f(x) = 1 si x>=0, sino -1 (Correcto para targets con -1)")

    # Parametros
    try:
        max_epochs = int(input("\nIngresa el numero maximo de iteraciones deseadas: "))
        learning_rate_input = input("Ingresa tasa de aprendizaje(alfa) (de 0 a 1): ")
        learning_rate = float(learning_rate_input) if learning_rate_input else 1.0
    except ValueError:
        print("Entrada invalida.")
        return

    print("\nCalculos")
    print(f"Alfa: {learning_rate}")

    # Bucle de Entrenamiento
    for epoch in range(max_epochs):
        print(f"\n>>> ITERACIÓN {epoch + 1} <<<")
        total_errors_in_epoch = 0
        # Recorremos cada ejemplo de entrenamiento
        for idx, sample in enumerate(training_data):
            iteration_on_sample = 0
            while True:
                iteration_on_sample += 1
                limit_attempts = max_epochs
                if iteration_on_sample > limit_attempts:
                    print(f" --> Se supero el límite de iteraciones ({limit_attempts}) para esta muestra.")
                    print("  -> Pasando forzosamente a la siguiente muestra...")
                    total_errors_in_epoch += 1
                    break

                prefix = f"[Muestra #{idx + 1}]"
                if iteration_on_sample > 1:
                    prefix = f"[Muestra #{idx + 1} - Reintento {iteration_on_sample - 1}]"

                print(f"\n  {prefix} Entradas: {sample['inputs']} | Esperado: {sample['target']}")
                print(f"  Pesos actuales: {[round(w, 4) for w in weights]}")
                # Producto
                weighted_sum = 0
                calculation_steps = []
                for i in range(len(weights)):
                    val = sample['inputs'][i] * weights[i]
                    weighted_sum += val
                    calculation_steps.append(f"({sample['inputs'][i]}*{weights[i]:.2f})")
                formula_str = " + ".join(calculation_steps)
                print(f" Sumatoria: {formula_str} = {weighted_sum:.4f}")

                prediction = step_function(weighted_sum, activation_mode)
                print(f"Aplicando funcion de tranferencia FH({weighted_sum:.4f}) = {prediction}")

                # calculo error
                error = sample['target'] - prediction
                print(f"  Error: {sample['target']} - {prediction} = {error}")

                # recalculando matriz de pesos
                if error != 0:
                    print("  -> Ele error es doferente de 0. por lo tanto ---->> Recalculando pesos...")
                    # total_errors_in_epoch += 1  afectar el conteo global

                    for i in range(len(weights)):
                        w_old = weights[i]
                        delta = learning_rate * error * sample['inputs'][i]
                        weights[i] += delta
                        print(
                            f" w{i} nuevo = {w_old:.4f} + ({learning_rate} * {error} * {sample['inputs'][i]}) = {weights[i]:.4f}")

                    print(" -> Volviendo a validar el vector con los nuevos pesos...")

                else:
                    print("  -> EL error es iguala a 0 , pasando al siguiente vector")
                    break

        if total_errors_in_epoch == 0:
            is_perfect = True
            for s in training_data:
                ws = sum(s['inputs'][i] * weights[i] for i in range(len(weights)))
                if step_function(ws, activation_mode) != s['target']:
                    is_perfect = False
                    break

            if is_perfect:
                print(f"\n-> Convergencia alcanzada en la iteración {epoch + 1}")
                break
    # IMORIMIR RESUKTADOIS
    print("\nIMPRESION DE RESULTADOS")
    print(f"MATRIZ DE PESOS FINAL: {[round(w, 4) for w in weights]}")

    correct_count = 0
    #print("\nVerificación de la tabla:")
    print(f"{'Bias':<5} {'Entradas':<15} {'Esperado':<10} {'Obtenido':<10} {'Estado'}")
    print("-" * 60)

    for sample in training_data:
        weighted_sum = 0
        for i in range(len(weights)):
            weighted_sum += sample['inputs'][i] * weights[i]
        prediction = step_function(weighted_sum, activation_mode)
        match = prediction == sample['target']
        status = "CONVERGIO" if match else "NO CONVERGIO"
        if match: correct_count += 1
        inputs_str = str(sample['inputs'][1:])
        print(f"{1:<5} {inputs_str:<15} {sample['target']:<10} {prediction:<10} {status}")
    accuracy = (correct_count / n_samples) * 100
    print(f"\n>> Porcentaje de aprendizaje: {accuracy:.2f}%")

if __name__ == "__main__":
    main()