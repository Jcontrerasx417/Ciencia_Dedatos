#Cargar el archivo pacientes.csv, escalar las columnas edad y colesterol, y luego convertirlo al formato solicitado.
import pandas as pd
from sklearn.preprocessing import StandardScaler
import math
import matplotlib.pyplot as plt
import joblib


# 1. Cargar el archivo CSV
df = pd.read_csv('pacientes.csv')
#Realizar un grafico de dispersión entre edad y colesterol, coloreando los puntos según el problema_cardiaco
#imprimir el maximo y el minimo de la edad y del colesterol
print("Edad - Max:", df['edad'].max(), "Min:", df['edad'].min())
print("Colesterol - Max:", df['colesterol'].max(), "Min:", df['colesterol'].min())

#Imprimir una grafica para ver la distribucion de los puntos
plt.scatter(df['edad'], df['colesterol'], c=df['problema_cardiaco'], cmap='viridis')
plt.xlabel('Edad')
plt.ylabel('Colesterol')
plt.title('Dispersión entre Edad y Colesterol')
plt.colorbar(label='Problema Cardiaco')
plt.show()
                    
#Cargar el modelo de escalado de joblib del archivo scaler.joblib

scaler = joblib.load('scaler.jb')
#Con esta función ce una red neuronal se va a predecir si va a tener problemas cardiacos o no, se va a usar el modelo de escalado para escalar las columnas edad y colesterol 
def predecir_problema_cardiaco(edad, colesterol):
    # Escalar las columnas X1,x2 usando el modelo de escalado cargado
    datos_transformados = scaler.transform([[edad, colesterol]])
    X1 = datos_transformados[0, 0]*2
    X2 = datos_transformados[0, 1]*2
    print("Datos escalados - Edad:", X1, "Colesterol:", X2)
    # Convertir al formato solicitado
    """Compute a forward pass of the network."""
    a1 = 1 / (1 + math.exp(-(0.10 + (-0.49 * X1) + (-0.30 * X2))))
    a2 = 1 / (1 + math.exp(-(0.10 + (0.44 * X1) + (0.23 * X2))))
    a3 = 1 / (1 + math.exp(-(0.10 + (-0.38 * X1) + (0.40 * X2))))
    a4 = 1 / (1 + math.exp(-(0.10 + (0.41 * X1) + (0.20 * X2))))
    a5 = 1 / (1 + math.exp(-(0.10 + (-0.44 * X1) + (-0.46 * X2))))
    a6 = 1 / (1 + math.exp(-(0.10 + (0.42 * X1) + (0.18 * X2))))
    a7 = 1 / (1 + math.exp(-(0.10 + (0.26 * a1) + (0.27 * a2) + (-0.38 * a3) + (-0.14 * a4) + (-0.15 * a5) + (0.029 * a6))))
    a8 = 1 / (1 + math.exp(-(0.10 + (0.44 * a1) + (0.31 * a2) + (-0.39 * a3) + (-0.43 * a4) + (0.044 * a5) + (-0.014 * a6))))
    a9 = 1 / (1 + math.exp(-(0.10 + (-0.12 * a1) + (-0.013 * a2) + (0.071 * a3) + (-0.029 * a4) + (-0.34 * a5) + (-0.23 * a6))))
    a10 = 1 / (1 + math.exp(-(0.10 + (0.36 * a1) + (0.28 * a2) + (-0.24 * a3) + (0.26 * a4) + (0.40 * a5) + (-0.16 * a6))))
    a11 = 1 / (1 + math.exp(-(0.10 + (0.47 * a7) + (0.31 * a8) + (0.29 * a9) + (-0.13 * a10))))
    a12 = 1 / (1 + math.exp(-(0.10 + (0.33 * a7) + (-0.34 * a8) + (0.074 * a9) + (-0.22 * a10))))
    a13 = math.tanh(0.10 + (0.28 * a11) + (0.42 * a12))
    return a13

# Crear un DataFrame con los datos de entrada
edad=int(input("Ingrese la edad: "))
colesterol=int(input("Ingrese el colesterol: "))
resultado = predecir_problema_cardiaco(edad, colesterol)
# Clasificación final
clase = 1 if resultado >= 0 else -1

print("Resultado de la predicción:", resultado)
print("Clase predicha:", clase)
if clase == 1:
    print("El paciente Si presenta problema cardíaco")
else:
    print("El paciente No presenta problema cardíaco")

