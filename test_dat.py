import pandas as pd
import os
from AlgoritmoEDAS import GeneradorMetricas, AlgoritmoEDAS

def evaluar_dataset_csv(ruta_archivo: str, target_col: str, separador: str = ','):
    """
    Lee un archivo CSV, lo procesa por el pipeline EDAS y exporta el ranking.
    """
    print(f"[{ruta_archivo}] Iniciando carga...")
    
    # 1. Lectura segura del CSV
    if not os.path.exists(ruta_archivo):
        raise FileNotFoundError(f"Error: No se encontró el archivo en {ruta_archivo}")
        
    try:
        # Cargamos el CSV. El parámetro 'sep' es crucial para datasets en español
        df = pd.read_csv(ruta_archivo, sep=separador)
    except Exception as e:
        raise RuntimeError(f"Error al leer el CSV: {e}")

    # Validar que el Target exista antes de procesar
    if target_col not in df.columns:
        raise ValueError(f"La columna objetivo '{target_col}' no existe. Columnas disponibles: {list(df.columns)}")

    print(f"Dataset cargado: {df.shape[0]} filas x {df.shape[1]} columnas.")

    # 2. Pipeline: Extracción de Métricas
    print("Calculando métricas estadísticas...")
    # Opcional: Podrías añadir un df.dropna(subset=[target_col]) aquí para limpiar la variable predictiva
    matriz_decision = GeneradorMetricas.crear_matriz(df, target_col=target_col)

    # 3. Pipeline: Ejecución del Algoritmo
    print("Ejecutando motor EDAS...")
    motor = AlgoritmoEDAS(
        pesos=[0.4, 0.1, 0.3, 0.2], # Ajusta estos pesos según tu criterio
        criterios_tipo=['max', 'max', 'min', 'min']
    )
    ranking_final = motor.fit_transform(matriz_decision)

    # 4. Exportación automática
    # Genera un nuevo archivo en la misma carpeta agregando "_ranking" al nombre
    ruta_exportacion = ruta_archivo.replace('.csv', '_ranking.csv')
    ranking_final.to_csv(ruta_exportacion)
    
    print(f"¡Éxito! Ranking completo guardado en: {ruta_exportacion}\n")
    return ranking_final

# ==========================================
# PUNTO DE EJECUCIÓN (Ejemplo de uso)
# ==========================================
if __name__ == "__main__":
    # Cambia esto por la ruta real de tu archivo en el Mac
    # Ejemplo: "/Users/ardila/Documents/EDAs algorithm/datos/dataset_sensores.csv"
    MI_ARCHIVO = "winequality-red.csv" 
    MI_TARGET = "quality" 
    
    # IMPORTANTE: En bases de datos de Colombia a veces el separador es ';'
    # Si te da error de que solo hay 1 columna, cambia separador a ';'
    try:
        ranking = evaluar_dataset_csv(MI_ARCHIVO, MI_TARGET, separador=';')
        #ranking = evaluar_dataset_csv(MI_ARCHIVO, MI_TARGET, separador=',')
        print("--- TOP 5 ATRIBUTOS RECOMENDADOS ---")
        print(ranking[['Score_AS', 'Relevancia_Target', 'Pct_Nulos']].head(5))
    except Exception as error:
        print(error)