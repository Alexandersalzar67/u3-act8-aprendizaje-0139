import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

print("Alexander Salazar 0139")

# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 52: Clasificación de vehículos por eficiencia energética
datos_autos = {
    "Auto_ID": [f"CAR-{i:03d}" for i in range(1, 13)],
    "Potencia_HP": [95, 105, 90, 110, 450, 520, 480, 550, 190, 210, 180, 220],
    "Consumo_Km_Litro": [22, 24, 21, 23, 6, 5, 6.5, 5.5, 13, 14, 12.5, 13.5],
    "Segmento_Auto": [
        "Compacto Urbano", "Subcompacto", "Híbrido Chico",
        "Compacto Urbano", "Deportivo V8", "Superauto",
        "Pickup Pesada", "Deportivo V8", "Sedán Mediano",
        "SUV Familiar", "Crossover", "Sedán Mediano"
    ]
}

# Creamos el DataFrame
df = pd.DataFrame(datos_autos)

# Guardamos los datos en un archivo CSV
df.to_csv("datos/clasificacion_autos.csv", index=False)

print("--- DATOS ORIGINALES DE VEHÍCULOS ---")
print(df.head(6))

# Seleccionamos las variables numéricas para entrenar el modelo
X = df[["Potencia_HP", "Consumo_Km_Litro"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de vehículos
modelo_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Entrenamos el modelo y asignamos cada vehículo a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- VEHÍCULOS AGRUPADOS POR EL MODELO ---")
print(df[[
    "Auto_ID",
    "Potencia_HP",
    "Consumo_Km_Litro",
    "Segmento"
]])

# Diccionario de recomendaciones estratégicas por segmento
catalogo_recomendaciones = {
    0: "Vehículos eficientes: ideales para ahorro de combustible y uso urbano",
    1: "Vehículos deportivos: recomendados para alto rendimiento y potencia",
    2: "Vehículos familiares: equilibrio entre potencia, comodidad y consumo"
}

# Mapeamos la recomendación según el segmento asignado
df["Recomendacion"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN DE VEHÍCULOS ACTIVO ---")

for _, fila in df.iterrows():
    print(
        f"Vehículo {fila['Auto_ID']} "
        f"(Grupo {fila['Segmento']}) -> "
        f"Recomendar: {fila['Recomendacion']}"
    )

# Guardamos los resultados de la clasificación
df.to_csv("datos/autos_clasificados.csv", index=False)

# Gráfica de clasificación de vehículos
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Potencia_HP",
    y="Consumo_Km_Litro",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title(
    "Clasificación de Vehículos por Eficiencia Energética",
    fontsize=14
)

plt.xlabel("Potencia del Motor (HP)", fontsize=11)
plt.ylabel("Consumo de Combustible (Km/Litro)", fontsize=11)

plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

print("Alexander Salazar 0139")

