import pandas as pd
import numpy as np
import time
#esto genera datos random para probar el algoritmo
# Importamos ambas clases de tu archivo principal
from AlgoritmoEDAS import GeneradorMetricas, AlgoritmoEDAS

print("Generando dataset simulado de 5000x15...")
np.random.seed(42)
datos_simulados = np.random.rand(5000, 15)
columnas = [f'Sensor_{i}' for i in range(1, 15)] + ['Target_Output']
df_masivo = pd.DataFrame(datos_simulados, columns=columnas)

# Inyectamos trampas para ver si EDAS es inteligente:
# Hacemos que el Sensor_5 sea MUY bueno prediciendo el Target
df_masivo['Sensor_5'] = df_masivo['Target_Output'] * 0.85 + np.random.rand(5000) * 0.15
# Hacemos que el Sensor_10 tenga muchísimos nulos
df_masivo.loc[0:2500, 'Sensor_10'] = np.nan 

# ----------------- INICIA EL PIPELINE -----------------
inicio = time.time()

# PASO 1: Generar la Matriz de Decisión
print("\n1. Extrayendo métricas de los 14 atributos...")
matriz_decision = GeneradorMetricas.crear_matriz(df_masivo, target_col='Target_Output')

# PASO 2: Configurar EDAS (2 criterios Max, 2 criterios Min)
# Pesos: Relevancia(40%), Varianza(10%), Nulos(30%), Redundancia(20%)
motor = AlgoritmoEDAS(
    pesos=[0.4, 0.1, 0.3, 0.2], 
    criterios_tipo=['max', 'max', 'min', 'min']
)

# PASO 3: Ejecutar
print("2. Evaluando distancias multicriterio...")
ranking = motor.fit_transform(matriz_decision)

fin = time.time()

print(f"\n--- TOP 5 MEJORES ATRIBUTOS (Tiempo: {fin - inicio:.3f} segundos) ---")
# Mostramos las métricas completas de los 5 mejores
print(ranking.head(5))