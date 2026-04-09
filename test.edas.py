import pandas as pd
from AlgoritmoEDAS import AlgoritmoEDAS

# 1. Creamos un "Toy Dataset" (Matriz de Decisión)
# Supongamos que evaluamos 3 variables predictivas basándonos en 2 criterios:
# C1: Relevancia (Beneficio - Max)
# C2: Porcentaje de Nulos (Costo - Min)

datos = {
    'Relevancia_Target': [0.90, 0.40, 0.85], # El Atributo A y C son muy buenos aquí
    'Porcentaje_Nulos':  [0.60, 0.05, 0.10]  # El Atributo A tiene muchos nulos (malo)
}

matriz_decision = pd.DataFrame(datos, index=['Atributo_A', 'Atributo_B', 'Atributo_C'])

print("--- MATRIZ DE DECISIÓN ORIGINAL ---")
print(matriz_decision)

# 2. Instanciamos el Motor
# Le damos 60% de peso a la relevancia y 40% al costo de los nulos
motor = AlgoritmoEDAS(
    pesos=[0.6, 0.4], 
    criterios_tipo=['max', 'min']
)

# 3. Ejecutamos
ranking_final = motor.fit_transform(matriz_decision)

print("\n--- RANKING FINAL EDAS ---")
print(ranking_final[['Score_AS']])