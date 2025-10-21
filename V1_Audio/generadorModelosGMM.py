import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
import os
from sklearn.mixture import GaussianMixture
from procesamiento_audio2 import build_melspectrogram
from sklearn.preprocessing import StandardScaler
import pickle 
import datetime

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") # para evitar sobreescribir los archivos

############HYPERPARAMETROS###################
SR=44100 #Hz
FFT_SIZE = 4096
HOP_LENGTH = int(FFT_SIZE * 0.5)
N_MELS = 50

audio_route='/home/alvaro/TFG/Almacenamiento/audio/norm_600s.wav'

#########EXTRACCION DE DATOS#############
normal_dataset = build_melspectrogram(
    #audio_route='/home/alvaro/TFG/Almacenamiento/audio/david_audio_normal_60s.wav', 
    audio_route, 
    n_fft=FFT_SIZE, 
    hop_length=HOP_LENGTH, 
    n_mels=N_MELS
).T.astype(np.float64)  # Convertir a float64

# Normalizar los datos
scaler = StandardScaler()
normal_dataset_scaled = scaler.fit_transform(normal_dataset)

fig, ax = plt.subplots(figsize=(6, 3.84))
fig2, ay = plt.subplots(figsize=(6, 3.84))

n_components = range(1, 40)
covariance_types = ['tied', 'diag', 'spherical'] 
#covariance_types = ['tied', 'full', 'diag', 'spherical'] # full, tied, diag, spherical
results= []

for covariance_type in covariance_types:
    valores_bic = []
    valores_aic = []
    for i in n_components:
        try:
            modelo = GaussianMixture(
                n_components=i, 
                covariance_type=covariance_type,
                reg_covar=1e-6,  # Regularización
                random_state=42   # Para reproducibilidad, evita aleatoriedad, hace que se parta desde el mismo punto 
                                    # a la hora de iniciar las posiciones de las gaussianas
            )
            modelo = modelo.fit(normal_dataset_scaled)
            valores_bic.append(modelo.bic(normal_dataset_scaled))
            valores_aic.append(modelo.aic(normal_dataset_scaled))
        except Exception as e:
            print(f"Error con n_components={i}, covariance_type={covariance_type}: {e}")
            # Usar un valor muy alto para indicar que falló
            valores_bic.append(np.inf)
            valores_aic.append(np.inf)
    
    # Filtrar valores infinitos antes de buscar el mínimo
    valores_bic_validos = [v for v in valores_bic if v != np.inf]
    if valores_bic_validos:
        min_bic = min(valores_bic_validos)
        n_comp = valores_bic.index(min_bic) + 1  # +1 porque range empieza en 1
        results.append({
            "covariance_type": covariance_type,
            "best_ncomp": n_comp,
            "min_bic": min_bic
        })
        ax.plot(n_components, valores_bic, label=covariance_type)
        ay.plot(n_components, valores_aic, label=covariance_type)
        
ax.set_title("Valores BIC")
ax.set_xlabel("Número componentes")
ax.legend()
#fig.savefig("/home/alvaro/TFG/Almacenamiento/graficas/n600/modelTunning")
fig.savefig(audio_route.replace('audio', 'graficas').replace('.wav', '') + f'/modelTunning_{timestamp}')

ay.set_title("Valores AIC")
ay.set_xlabel("Número componentes")
ay.legend()
#fig2.savefig("/home/alvaro/TFG/Almacenamiento/graficas/n600/modelTunning2")
fig.savefig(audio_route.replace('audio', 'graficas').replace('.wav', '') + f'/modelTunning2_{timestamp}')

if results:
    best_result = min(results, key=lambda x: x["min_bic"])
    print(f"Best parameters: n_components={best_result['best_ncomp']}, covariance_type={best_result['covariance_type']}")

    ######### GUARDAR EL MODELO EN UN PICKLE #############
    gm = GaussianMixture(
        n_components=best_result['best_ncomp'], 
        covariance_type=best_result['covariance_type'],
        reg_covar=1e-6,
        random_state=42
    )
    gm = gm.fit(normal_dataset_scaled)

    #file_path = '/home/alvaro/TFG/Almacenamiento/models/modelo_normal_60s.pkl'
    file_path = 'TFG/Almacenamiento/models/norm_600s/modelo_n600.pkl'

    # Guardar tanto el modelo como el scaler
    with open(file_path, 'wb') as file:
        pickle.dump({'model': gm, 'scaler': scaler}, file)

    print(f"Object saved to {file_path}")
else:
    print("No se pudo ajustar ningún modelo correctamente")