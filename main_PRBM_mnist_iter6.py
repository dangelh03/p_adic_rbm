import numpy as np
import time
import os
import matplotlib.pyplot as plt
from option import args
# ORIGINAL: from PRBM import Padic_BernoulliRBM   (siempre la versión original, lenta)
# CAMBIO: se elige con --usar_prbm_original (por defecto PRBM_optimizado.py); ver prbm_selector.py.
from prbm_selector import obtener_prbm, nombre_prbm   # NUEVO: elige PRBM.py u optimizada según --usar_prbm_original
Padic_BernoulliRBM = obtener_prbm(args)
from TreeGen import Image2V
from modelos_io import guardar_modelo   # NUEVO: guarda indicando el orden de píxeles (ver modelos_io.py)
from torchvision.datasets import MNIST

# Cargar datos
dataset_train = MNIST(root='./data', train=True, download=True)
train_X = dataset_train.data.numpy()

imgs = train_X[:100]
image2v = Image2V(args)
start = time.time()
V = image2v.img_tree_array(imgs)
print('success: convert images to 1D tree_based arrays.')
print("tree_array generation time: %.2fs" % (time.time() - start))

n_components = args.n_features
h_components = args.h_features
n_iterations = 1000
epoch = 1000

# Guardar historiales para graficar al final
pl_histories = {}
training_times = {}

# Entrenar un modelo por cada rad_supp
# ORIGINAL: for k in range(1, 6):   -> entrenaba k=1..5, pero más abajo se graficaba k=1..6
#           (KeyError en pl_histories[6]). Ahora entrenamiento y gráfica comparten `radios`.
radios = list(range(args.rad_min, args.rad_max + 1))   # por defecto 1..2l (=1..6 con p=3, l=3)
for k in radios:
    # ORIGINAL: ... (p^k={3**k} ...)  -> 3 fijo; ahora args.p
    print(f'\n--- Entrenando rad_supp={k} (p^k={args.p**k} pesos activos) ---')
    start = time.time()

    rbm = Padic_BernoulliRBM(random_state=0,
                             verbose=True,
                             learning_rate=.01,
                             n_iter=n_iterations,
                             n_components=n_components,
                             h_components=h_components,
                             batch_size=50,
                             rad_supp=k,
                             args=args)
    rbm.fit(V)

    elapsed = time.time() - start
    pl_histories[k] = rbm.pl_history
    training_times[k] = elapsed

    # ORIGINAL: guardaba model_epoch{epoch}_{w,a_visible,b_hidden}_k_{k}.csv en ./saved_models/
    #           sin indicar el orden de píxeles ni p, l (se podían mezclar sin aviso).
    # CAMBIO: guardar_modelo escribe en <dir_modelos>/<orden>_p<p>_l<l>/k<k>/ junto con
    #         un meta.json que cargar_modelo verifica al leer.
    guardar_modelo(rbm, args, k, extra={'n_train': len(imgs), 'segundos': round(elapsed, 2)})

    print(f'rad_supp={k} completado en {elapsed:.2f}s')

# Graficar curvas de convergencia
colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628']
plt.figure(figsize=(12, 6))
# ORIGINAL: for k in range(1, 7): ... color=colors[k-1] ... {3**k}
# CAMBIO: se itera sobre los mismos `radios` entrenados, el color se toma con módulo
#         (hay 6 colores pero ahora pueden ser más radios) y 3 -> args.p.
for k in radios:
    plt.plot(range(1, len(pl_histories[k]) + 1),
             pl_histories[k],
             color=colors[(k-1) % len(colors)],
             label=f'rad_supp={k} (p^k={args.p**k} pesos, {training_times[k]:.0f}s)')

plt.xlabel('Iteración')
plt.ylabel('Pseudo-likelihood')
plt.title(f'Convergencia por radio p-ádico (p={args.p}, orden={args.orden})')  # ORIGINAL: (p=3) fijo
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f'./saved_models/convergencia_por_radio_{args.orden}_p{args.p}_l{args.l}.png')  # ORIGINAL: nombre fijo (se pisaba entre órdenes)
plt.show()

print('\nEntrenamiento completo para todos los radios.')
