import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
# Jesus Arriaga 0019
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Datos del Ejercicio No 5: Comportamiento de abandono de carrito web
datos_carritos = {
    "Sesion_ID": [f"S-{i:03d}" for i in range(1, 13)],
    "Tiempo_Sitio_Min": [1.5, 2.0, 1.2, 1.8, 18.0, 22.0, 20.5, 19.0, 7.5, 8.0, 7.0, 8.5],
    "Paginas_Vistas": [2, 3, 2, 3, 25, 30, 28, 26, 10, 11, 9, 12],
    "Dispositivo": ["Móvil", "Móvil", "Móvil", "Tablet", "Desktop", "Desktop", "Desktop", "Laptop", "Móvil", "Laptop", "Tablet", "Móvil"]
}

df = pd.DataFrame(datos_carritos)
df.to_csv("datos/abandono_carritos.csv", index=False)

print("--- DATOS ORIGINALES DE CARRITOS WEB ---")
print(df.head(6))

from sklearn.preprocessing import StandardScaler

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Tiempo_Sitio_Min", "Paginas_Vistas"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

from sklearn.cluster import KMeans

# Definimos 3 grupos (clusters) de sesiones de navegación
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada sesión a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- SESIONES AGRUPADAS POR EL MODELO ---")
print(df[["Sesion_ID", "Tiempo_Sitio_Min", "Paginas_Vistas", "Segmento"]])

# Diccionario de acciones/estrategias de retención por segmento detectado
catalogo_recomendaciones = {
    0: "Recordatorio por correo con cupón de descuento del 10% para incentivar cierre",
    1: "Asistencia personalizada en vivo (chat) y envío prioritario sin costo",
    2: "Notificación push inmediata con oferta relámpago antes de abandonar el sitio"
}

# Mapeamos la acción recomendada según el segmento asignado
df["Accion_Recomendada"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECUPERACIÓN DE CARRITOS ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Sesión {fila['Sesion_ID']} (Grupo {fila['Segmento']} | {fila['Dispositivo']}) -> Acción: {fila['Accion_Recomendada']}")

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Paginas_Vistas",
    y="Tiempo_Sitio_Min",
    hue="Segmento",
    style="Dispositivo",
    palette="viridis",
    s=150
)

plt.title("Segmentación de Sesiones por Comportamiento de Abandono de Carrito", fontsize=14)
plt.xlabel("Páginas Vistas por Sesión", fontsize=11)
plt.ylabel("Tiempo en el Sitio (Minutos)", fontsize=11)
plt.legend(title="Clúster / Dispositivo")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print('programa realizado por Jesus Arriaga 0019')