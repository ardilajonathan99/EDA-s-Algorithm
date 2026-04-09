import numpy as np
import pandas as pd

class GeneradorMetricas:
    
    @staticmethod
    def crear_matriz(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        matriz = pd.DataFrame(index=X.columns)
        
        # 1. Relevancia (Beneficio - max): Correlación absoluta con el Target
        matriz['Relevancia_Target'] = X.corrwith(y).abs()
        
        # 2. Varianza Escalada (Beneficio - max)
        matriz['Varianza_Norm'] = X.var() / X.mean().replace(0, 1)
        
        # 3. Nulos (Costo - min): Porcentaje de datos faltantes
        matriz['Pct_Nulos'] = X.isnull().mean()
        
        # 4. Redundancia (Costo - min): Correlación media con otros atributos
        corr_matrix = X.corr().abs()
        matriz['Redundancia_Media'] = (corr_matrix.sum(axis=1) - 1) / (len(X.columns) - 1)
        
        return matriz.fillna(0)

class AlgoritmoEDAS: 

    #Constructor
    def __init__(self, pesos=None, criterios_tipo=None):
        self.pesos = pesos
        self.criterios_tipo = criterios_tipo
        

    # Metodos
    def _calcular_solucion_promedio(self, matriz_decision):

        return matriz_decision.mean(axis=0)
        

    def _calcular_distancias(self, matriz_decision, AV):
        # Método privado: Calcula matrices PDA (Positiva) y NDA (Negativa)
        PDA = pd.DataFrame(0.0, index=matriz_decision.index, columns=matriz_decision.columns)
        NDA = pd.DataFrame(0.0, index=matriz_decision.index, columns=matriz_decision.columns)

        AV_seguro = AV.replace(0, 1e-10)

        for i, col in enumerate(matriz_decision.columns):
            tipo = self.criterios_tipo[i]
            
            # Operaciones vectorizadas: np.maximum aplica la función ReLU matemática a toda la columna a la vez
            if tipo == 'max':  # Criterio de Beneficio
                PDA[col] = np.maximum(0, (matriz_decision[col] - AV_seguro[col]) / AV_seguro[col])
                NDA[col] = np.maximum(0, (AV_seguro[col] - matriz_decision[col]) / AV_seguro[col])
            elif tipo == 'min':  # Criterio de Costo
                PDA[col] = np.maximum(0, (AV_seguro[col] - matriz_decision[col]) / AV_seguro[col])
                NDA[col] = np.maximum(0, (matriz_decision[col] - AV_seguro[col]) / AV_seguro[col])
            else:
                raise ValueError(f"Tipo de criterio no reconocido: {tipo}. Use 'max' o 'min'.")
        return PDA, NDA
    


    def _calcular_sumas_ponderadas(self, PDA, NDA):
        # Multiplicamos cada celda por el peso de su columna y sumamos horizontalmente (axis=1)
        SP = (PDA * self.pesos).sum(axis=1)
        SN = (NDA * self.pesos).sum(axis=1)
        return SP, SN

    def _normalizar_y_puntuar(self, SP, SN):
        # Normalizamos buscando el valor máximo de las sumas (protegiendo contra división por cero)
        max_SP = SP.max() if SP.max() != 0 else 1e-10
        max_SN = SN.max() if SN.max() != 0 else 1e-10
        
        NSP = SP / max_SP
        NSN = 1 - (SN / max_SN)
        
        # AS: Puntaje final de evaluación
        AS = 0.5 * (NSP + NSN)
        return NSP, NSN, AS

    def fit_transform(self, matriz_decision):
        """
        Orquesta la ejecución del algoritmo y retorna el ranking.
        """
        # Validación de pesos
        num_criterios = len(matriz_decision.columns)
        if self.pesos is None:
            self.pesos = np.ones(num_criterios) / num_criterios
        else:
            self.pesos = np.array(self.pesos)
            
        if self.criterios_tipo is None:
            raise ValueError("Debes definir 'criterios_tipo' (ej. ['max', 'min', ...])")

        # Flujo de ejecución privado
        AV = self._calcular_solucion_promedio(matriz_decision)
        PDA, NDA = self._calcular_distancias(matriz_decision, AV)
        SP, SN = self._calcular_sumas_ponderadas(PDA, NDA)
        NSP, NSN, AS = self._normalizar_y_puntuar(SP, SN)

        # Construcción del resultado final preservando el contexto
        resultados = pd.DataFrame({
            'Score_AS': AS,
            'Virtudes_(NSP)': NSP,
            'Defectos_(NSN)': NSN
        })
        
        # Unimos el puntaje con los datos originales para entender el "por qué"
        ranking = resultados.join(matriz_decision).sort_values(by='Score_AS', ascending=False)
        return ranking