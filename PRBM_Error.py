import time
import numpy as np
from option import args
# ORIGINAL: from PRBM import Padic_BernoulliRBM   (siempre la versión original, lenta)
# CAMBIO: se elige con --usar_prbm_original (por defecto PRBM_optimizado.py); ver prbm_selector.py.
from prbm_selector import obtener_prbm, nombre_prbm   # NUEVO: elige PRBM.py u optimizada según --usar_prbm_original
Padic_BernoulliRBM = obtener_prbm(args)
#from keras.datasets import mnist
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
import os
from TreeGen import Image2V
from modelos_io import cargar_modelo, cargar_modelo_denso, existe_modelo_denso   # NUEVO: carga verificando orden/p/l (ver modelos_io.py); la RBM densa es el baseline
import metricas_generalizacion as mg   # NUEVO: evaluación vistas vs no vistas (generalización)
from numpy import linalg as LA
from skimage.transform import resize

n_iterations = args.n_iterations
n_components = args.n_features
image2v = Image2V(args)


# train_x is an array of shape (60000,28,28)
#(train_X, train_y), (test_X, test_y) = mnist.load_data()
dataset_train = MNIST(root="./data", train=True, download=True)
dataset_test = MNIST(root="./data", train=False, download=True)
train_X = dataset_train.data.numpy()
train_y = dataset_train.targets.numpy()
test_X = dataset_test.data.numpy()
test_y = dataset_test.targets.numpy()
print('X_train: ' + str(train_X.shape))
print('Y_train: ' + str(train_y.shape))
print('X_test:  ' + str(test_X.shape))
print('Y_test:  ' + str(test_y.shape))

# plt.figure(figsize=(6, 6))
# for i, comp in enumerate(train_X[:100]):
#     plt.subplot(10, 10, i + 1)
#     plt.imshow(comp.reshape((27, 27)), cmap=plt.cm.gray_r,
#                interpolation='nearest')
#     plt.xticks(())
#     plt.yticks(())
# plt.suptitle('Original Images', fontsize=16)
# # width and hight reserved for blank space
# plt.subplots_adjust(wspace=0.1, hspace=0.1)
# plt.show()

imgs = train_X[:100]
# ORIGINAL: resize(x, (27, 27), ...) fijo. Ahora N = p^l (args.N, calculado en option.py).
imgs = [resize(x, (args.N, args.N), mode='constant', anti_aliasing=True) for x in imgs]
imgs = np.array(imgs)
print("Originally Imported", len(imgs), "images")
image2v = Image2V(args)
start = time.time()
V = image2v.img_tree_array(imgs)
print('success: convert images to 1D tree_based arrays.')
end0 = time.time()
print("tree_array generation time: %.2fs" % (end0 - start))


apath = './saved_models/'
# epoch = 3000
epoch = 1000
save_dirs = [apath]
results = []
# NUEVO: historiales de pseudo-verosimilitud y tiempos (vienen del meta.json de cada modelo)
historias = {}
tiempos = {}
paradas = {}
modelos = {}   # NUEVO: {rad_supp: modelo PRBM cargado}, para reutilizarlos en la evaluación de generalización
metas = {}     # NUEVO: {rad_supp: meta.json}, para avisar si el modelo se entrenó con otro n_train/dataset


def error_antiguo(modelo):
    """Métrica ORIGINAL de este script (se conserva tal cual): 1 paso de Gibbs sobre las primeras
    100 imágenes y norma de Frobenius de (reconstrucción binaria - imagen en escala de grises),
    promediada sobre las imágenes. OJO: compara contra la imagen en grises, no contra la versión
    binarizada que ve el modelo, así que incluso una reconstrucción perfecta tendría error > 0; las
    métricas por píxel contra el objetivo binarizado están en la sección de generalización (abajo).
    Ahora es función para poder aplicarla también a la RBM densa."""
    gen = modelo.gibbs_sampling(1, np.array(V[:100]))
    gen = [image2v.V2image(x) for x in gen]
    errs = np.array([LA.norm(gen[i] - imgs[i]) for i in range(imgs.shape[0])])
    return errs.sum() / imgs.shape[0]
# ORIGINAL: for k in range(1, 7)  -> rango fijo. Ahora sale de --rad_min/--rad_max (por defecto 1..2l).
radios = list(range(args.rad_min, args.rad_max + 1))
for k in radios:
    rbm = Padic_BernoulliRBM(random_state=0,
                             verbose=True,
                             learning_rate=.01,
                             n_iter=n_iterations,
                             n_components=n_components,
                             # NUEVO (corrección de un error): faltaba h_components, así que se usaba
                             # el valor por defecto 4096; _mean_hiddens recorre range(h_components)
                             # e indexa intercept_hidden_[j] (solo 2187 entradas) -> IndexError.
                             h_components=args.h_features,
                             batch_size=50,
                             rad_supp=k,
                             args=args)

    # ORIGINAL: np.loadtxt de model_epoch{epoch}_{w,a_visible,b_hidden}_k_{k}.csv, sin
    #           comprobar con qué orden de píxeles se entrenaron.
    # CAMBIO: cargar_modelo verifica orden/p/l/tamaños y lanza un error si no coinciden.
    meta = cargar_modelo(rbm, args, k)   # (antes no se usaba el valor devuelto: es el meta.json)
    historias[k] = meta.get('pl_history', [])          # NUEVO: curva de pseudo-verosimilitud del entrenamiento
    tiempos[k] = meta.get('segundos')                   # NUEVO: segundos de entrenamiento (puede no existir)
    paradas[k] = meta.get('parada_temprana', False)     # NUEVO: si se detuvo antes de n_iter

    # ORIGINAL (cálculo en línea, ahora movido a la función error_antiguo de arriba, sin cambios):
    #   gen_x = rbm.gibbs_sampling(1, np.array(V[:100]))
    #   gen_x = [image2v.V2image(x) for x in gen_x]
    #   errors = [LA.norm(gen_x[i] - imgs[i]) for i in range(imgs.shape[0])]
    #   results.append(np.array(errors).sum()/imgs.shape[0])
    results.append(error_antiguo(rbm))
    modelos[k] = rbm      # NUEVO
    metas[k] = meta       # NUEVO

# ORIGINAL: levels = [k for k in range(1, 7)]
levels = radios

# ---------------------------------------------------------------------
# NUEVO: RBM densa (baseline) para dibujar SU error junto al de la PRBM en todos los radios.
# La entrena y guarda entrenar_todo.py (se omite con --sin_rbm_densa). Si no existe, se avisa y
# el script sigue solo con la PRBM.
# ---------------------------------------------------------------------
rbm_densa = None
meta_densa = None
error_densa_antiguo = None
if not args.sin_rbm_densa:
    if existe_modelo_denso(args):
        rbm_densa, meta_densa = cargar_modelo_denso(args)
        error_densa_antiguo = error_antiguo(rbm_densa)
    else:
        print('AVISO: no hay RBM densa guardada para esta configuración; se grafica solo la PRBM. '
              'Puede faltar o haberse entrenado con otro protocolo (algoritmo/inicialización/dimensiones): '
              'ejecuta entrenar_todo.py con los mismos flags (añade --forzar para reentrenarla).')

# plotting the points
plt.plot(levels, results, color='black', linestyle='dashed', linewidth=3,
         marker='o', markerfacecolor='blue', markersize=12, label='PRBM')
# NUEVO: el error de la RBM densa como línea horizontal (no depende de rad_supp), con la MISMA métrica
if error_densa_antiguo is not None:
    plt.axhline(error_densa_antiguo, color='red', linestyle='--', linewidth=2,
                label='RBM densa (%d pesos)' % (args.h_features * args.n_features))
plt.legend()

# setting x and y axis range
# plt.ylim(0, 1)
# plt.xlim(0, 7)

# naming the x axis
plt.ylabel('Errors')
# naming the y axis
# ORIGINAL: '$log_3$ ...' (3 fijo)
plt.xlabel('$\\log_{%d}$ of Number of parameters' % args.p)

# giving a title to my graph
plt.title('Erros p-adic RBM')

# function to show the plot
plt.show()

# =====================================================================
# NUEVO: curvas de convergencia por radio p-ádico (= por número de parámetros).
# Es el mismo gráfico de main_PRBM_mnist_iter6.py: una curva de pseudo-verosimilitud por cada
# rad_supp, con p^k pesos libres en la leyenda. Aparece DESPUÉS de la figura de errores de arriba.
# Los datos salen del meta.json guardado al entrenar (no se vuelve a entrenar nada).
# =====================================================================
colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628']
plt.figure(figsize=(12, 6))
for k in radios:
    h = historias.get(k, [])
    if len(h) == 0:
        print(f'AVISO: el modelo rad_supp={k} no tiene pl_history guardado; se omite en la gráfica.')
        continue
    etiqueta = f'rad_supp={k} (p^k={args.p**k} pesos'
    if tiempos.get(k) is not None:
        etiqueta += f', {tiempos[k]:.0f}s'
    if paradas.get(k):
        etiqueta += f', parada temprana en {len(h)}'
    etiqueta += ')'
    plt.plot(range(1, len(h) + 1), h, color=colors[(k - 1) % len(colors)], label=etiqueta)
# NUEVO: curva de pseudo-verosimilitud de la RBM densa (guardada en su meta.json)
if meta_densa is not None and len(meta_densa.get('pl_history', [])) > 0:
    hd = meta_densa['pl_history']
    plt.plot(range(1, len(hd) + 1), hd, color='black', linestyle='--', linewidth=2,
             label='RBM densa (%d pesos, %s)' % (args.h_features * args.n_features, meta_densa.get('algoritmo', '?').upper()))
plt.xlabel('Iteración')
plt.ylabel('Pseudo-likelihood')
plt.title(f'Convergencia por radio p-ádico (p={args.p}, orden={args.orden})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{args.dir_modelos.rstrip('/')}/convergencia_por_radio_{args.orden}_p{args.p}_l{args.l}.png")
plt.show()

# =====================================================================
# NUEVO: EVALUACIÓN DE GENERALIZACIÓN (vistas vs no vistas), PRBM y RBM densa en simultáneo.
# Detalle de las métricas en metricas_generalizacion.py. Parámetros (option.py): --n_eval,
# --eval_aleatorio, --eval_semillas, --n_gibbs, --mask_lado. Aparece DESPUÉS de las dos figuras
# anteriores (error y convergencia). Las figuras y el CSV se guardan en --dir_modelos.
# =====================================================================
print("\n=== Evaluación de generalización (vistas vs no vistas) ===")
# Conjunto VISTO: imágenes del split de entrenamiento con las que se entrenó (las primeras --n_train).
# Conjunto NO VISTO: split de TEST oficial de MNIST. Ambos se convierten con el MISMO Image2V
# (reescalado a N x N, umbral 0.3, orden de píxeles --orden) que se usó al entrenar.
idx_vistas = mg.indices_subconjunto(min(args.n_train, len(train_X)), args.n_eval, args.eval_aleatorio, args.seed)
idx_nuevas = mg.indices_subconjunto(len(test_X), args.n_eval, args.eval_aleatorio, args.seed)
V_vistas = np.array(image2v.img_tree_array([train_X[i] for i in idx_vistas]), dtype=float)
V_nuevas = np.array(image2v.img_tree_array([test_X[i] for i in idx_nuevas]), dtype=float)
print(f"vistas: {len(V_vistas)} imágenes (de las primeras {min(args.n_train, len(train_X))} de train) | "
      f"no vistas: {len(V_nuevas)} imágenes (de las {len(test_X)} de test) | "
      f"selección: {'aleatoria (semilla %d)' % args.seed if args.eval_aleatorio else 'las primeras'}")
# Avisos: si el modelo se entrenó con otro n_train o con otro dataset, el conjunto 'vistas' de aquí
# no tiene por qué coincidir con las imágenes de entrenamiento reales.
for k, m in metas.items():
    if m.get('n_train') is not None and m['n_train'] != args.n_train:
        print(f"AVISO: el modelo rad_supp={k} se entrenó con n_train={m['n_train']} pero --n_train={args.n_train}: "
              f"las imágenes 'vistas' pueden no ser las del entrenamiento. Pasa el mismo --n_train.")
    if m.get('dataset', 'mnist') != 'mnist':
        print(f"AVISO: el modelo rad_supp={k} se entrenó con dataset={m['dataset']!r} pero este script evalúa con MNIST.")
mask_V = mg.mascara_en_V(image2v, args.mask_lado)
res = mg.evaluar_todo(modelos, rbm_densa, {'vistas': V_vistas, 'no_vistas': V_nuevas},
                      V_vistas if len(V_vistas) else V_nuevas, mask_V, args.n_gibbs, args.eval_semillas)
mg.imprimir_tabla(res, radios, args.p, len(V_vistas), len(V_nuevas))
tag = f"{args.orden}_p{args.p}_l{args.l}"
carpeta = args.dir_modelos.rstrip('/')
print("CSV:", mg.guardar_csv(res, radios, args.p, f"{carpeta}/generalizacion_{tag}.csv"))
mg.graficar_generalizacion(res, radios, args, len(V_vistas), len(V_nuevas),
                           guardar_en=f"{carpeta}/generalizacion_{tag}.png")

# =====================================================================
# NUEVO: NÚMERO DE PARÁMETROS de cada modelo (PRBM por rad_supp y RBM densa) y su relación con el error.
# Se cuentan sobre los modelos ya cargados (no se reentrena). Aparece DESPUÉS de la figura de
# generalización. Salidas: tabla en consola, CSV y figura de dos paneles (parámetros vs rad_supp |
# error en no vistas vs nº de pesos), guardados en --dir_modelos.
# =====================================================================
cuentas = {k: mg.contar_parametros_modelo(m) for k, m in modelos.items()}
if rbm_densa is not None:
    cuentas['denso'] = mg.contar_parametros_modelo(rbm_densa)
mg.imprimir_tabla_parametros(cuentas, radios)
print("CSV:", mg.guardar_csv_parametros(cuentas, radios, f"{carpeta}/parametros_{tag}.csv"))
mg.graficar_parametros(cuentas, res, radios, args, len(V_nuevas),
                       guardar_en=f"{carpeta}/parametros_{tag}.png")
