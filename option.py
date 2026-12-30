import argparse

# =====================================================================
# option.py  (VERSIÓN CORREGIDA)
#
# Cambio principal respecto al original: las dimensiones del problema
# ya NO están fijas a p=3 (3**6, 3**7). Ahora se derivan de (p, l):
#
#     N          = p**l        lado de la imagen cuadrada (MNIST se reescala a N x N)
#     n_features = p**(2*l)    unidades visibles = N*N = número de hojas del árbol
#     h_features = p**(2*l)    unidades ocultas = n_features (el paper usa los MISMOS p^L sitios de G_L
#                              para v y h; antes era p**(2l+1) = p veces más ocultos, que NO está en el paper)
#     rad_max    = 2*l         máximo valor útil de rad_supp (con p**(2l) pesos
#                              no hay ninguna restricción: ver respuesta 1 de la
#                              conversación)
#
# Así basta con pasar --p y --l (p. ej. `--p 2 --l 5` -> imágenes de 32x32) y todo
# lo demás se recalcula solo. Se pueden seguir pasando --n_features/--h_features
# a mano, pero se validan para que no queden inconsistentes.
# =====================================================================

parser = argparse.ArgumentParser(description='p-adic RBM')

parser.add_argument('--p', type=int, default=3,
                    help='value of p')

parser.add_argument('--l', type=int, default=3,
                    help='value of l (las imágenes se reescalan a p^l x p^l)')

# ORIGINAL: default=3**6  (fijo para p=3, l=3)
parser.add_argument('--n_features', type=int, default=None,
                    help='number of visible. Por defecto p^(2l)')

# ORIGINAL: default=3**(7)  (fijo para p=3, l=3)
parser.add_argument('--h_features', type=int, default=None,
                    help='number of hidden. Por defecto p^(2l) = n_features, como en el paper; debe ser múltiplo de n_features')

# n_features should equal to n_components and should equal to p^{2l} for 2D images

parser.add_argument('--patch_per_image', type=int, default=16,
                    help='maximal image patches for each train image')

parser.add_argument('--patch_size', type=int, default=64,
                    help='output patch size')

parser.add_argument('--n_iterations', type=int, default=1000,
                    help='output patch size')

parser.add_argument('--save_models', action='store_false',
                    help='save all intermediate models')

parser.add_argument('--test_only', action='store_true',
                    help='set this option to test the model')

parser.add_argument('--k', type=int, default=1,
                    help='contrastive divergence order')

# ---------------------------------------------------------------------
# NUEVAS opciones (no existían en el original)
# ---------------------------------------------------------------------
# Orden de los píxeles en el vector V (lo lee TreeGen.Image2V):
#   'classic' = raster (comportamiento que tenías activo hasta ahora)
#   'tree'    = tree_index_gen (el etiquetado por camino del árbol del artículo)
parser.add_argument('--orden', type=str, default='classic',
                    choices=['classic', 'tree'],
                    help='ordenamiento de píxeles de Image2V')

# Barrido de rad_supp para el entrenamiento automático (entrenar_todo.py)
# y para PRBM_Error.py. Por defecto 1..2l.
parser.add_argument('--rad_min', type=int, default=1, help='primer rad_supp a entrenar/evaluar')
parser.add_argument('--rad_max', type=int, default=None, help='último rad_supp. Por defecto 2l')
# rad_supp del modelo que carga main_PRBM_mnist_test.py (por defecto rad_max)
parser.add_argument('--rad_eval', type=int, default=None, help='rad_supp a cargar en main_PRBM_mnist_test.py')

# Parámetros de entrenamiento usados por entrenar_todo.py
parser.add_argument('--n_train', type=int, default=100, help='nº de imágenes de entrenamiento')
parser.add_argument('--batch_size', type=int, default=50, help='tamaño de minibatch')
parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--seed', type=int, default=0, help='semilla del RNG')
parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'digits'],
                    help="'mnist' (torchvision) o 'digits' (sklearn, 8x8; solo para pruebas rápidas)")
parser.add_argument('--ordenes', type=str, nargs='+', default=None, choices=['classic', 'tree'],
                    help='lista de órdenes a entrenar en entrenar_todo.py (por defecto, solo --orden)')
parser.add_argument('--forzar', action='store_true',
                    help='reentrenar aunque ya exista el modelo guardado')
parser.add_argument('--dir_modelos', type=str, default='./saved_models/',
                    help='carpeta raíz donde se guardan los modelos (ver modelos_io.py)')

# ---------------------------------------------------------------------
# FLAG para elegir la implementación del PRBM (la lee prbm_selector.py):
#   - SIN el flag (por defecto): se usa PRBM_optimizado.py (versión vectorizada, rápida).
#   - CON --usar_prbm_original : se usa PRBM.py (versión original con bucles de Python, lenta).
# Ambas dan el mismo resultado salvo redondeo de coma flotante (comparadas numéricamente),
# así que el flag sirve para contrastar/auditar resultados, no para cambiar el modelo.
# Afecta a: entrenar_todo.py, PRBM_Error.py, main_PRBM_mnist_test.py,
# main_PRBM_mnist_iter6.py y evaluate_metrics_g.py (y por tanto graficar_reconstruccion.py).
# ---------------------------------------------------------------------
parser.add_argument('--usar_prbm_original', action='store_true',
                    help='usar PRBM.py (original, lenta) en vez de PRBM_optimizado.py (por defecto)')

# ---------------------------------------------------------------------
# PARADA TEMPRANA del entrenamiento (la leen PRBM.py y PRBM_optimizado.py a través de args).
# Con --early_stopping el entrenamiento se detiene si se cumplen A LA VEZ:
#   (a) sin mejora de la pseudo-verosimilitud durante --es_patience épocas seguidas, y
#   (b) varianza relativa de la pseudo-verosimilitud de las últimas --es_window épocas
#       (= var/media^2) menor que --es_tol_var ("la varianza tiende a 0").
# Sin el flag (por defecto) el entrenamiento hace las n_iterations completas, como antes.
# ---------------------------------------------------------------------
parser.add_argument('--early_stopping', action='store_true',
                    help='activar la parada temprana (ver criterio arriba)')
parser.add_argument('--es_patience', type=int, default=50,
                    help='épocas consecutivas sin mejora antes de poder parar')
parser.add_argument('--es_window', type=int, default=20,
                    help='nº de últimas épocas para medir la varianza de la pseudo-verosimilitud')
parser.add_argument('--es_min_delta', type=float, default=1e-4,
                    help='mejora RELATIVA mínima para contar como mejora (pl > mejor + delta*|mejor|)')
parser.add_argument('--es_tol_var', type=float, default=1e-6,
                    help='umbral de la varianza relativa var(ventana)/media(ventana)^2')

# ---------------------------------------------------------------------
# EVALUACIÓN DE GENERALIZACIÓN (la usa PRBM_Error.py a través de metricas_generalizacion.py)
# Se evalúa sobre dos conjuntos: imágenes VISTAS (las primeras --n_train del split de
# entrenamiento, o sea con las que se entrenó) e imágenes NO VISTAS (split de test oficial).
# ---------------------------------------------------------------------
parser.add_argument('--n_eval', type=int, default=200,
                    help='imágenes por conjunto (vistas / no vistas) en la evaluación de PRBM_Error.py')
parser.add_argument('--eval_aleatorio', action='store_true',
                    help='elegir los subconjuntos de evaluación al azar (con --seed) en vez de las primeras --n_eval')
parser.add_argument('--eval_semillas', type=int, default=3,
                    help='repeticiones del muestreo de Gibbs (semillas distintas) que se promedian por imagen')
parser.add_argument('--n_gibbs', type=int, default=1,
                    help='pasos de Gibbs para reconstruir/completar en la evaluación')
parser.add_argument('--mask_lado', type=int, default=None,
                    help='lado (en píxeles) del cuadrado central que se tapa en la prueba de completado. Por defecto N//3')

# RBM densa (baseline). entrenar_todo.py la entrena y guarda por defecto (junto a las PRBM);
# PRBM_Error.py la dibuja junto a las PRBM si existe. Con este flag se omite en ambos.
parser.add_argument('--sin_rbm_densa', action='store_true',
                    help='no entrenar/usar la RBM densa de comparación')

# ---------------------------------------------------------------------
# graficar_reconstruccion.py: MODO MULTI-RADIO (reconstrucciones en paralelo para varios rad_supp)
#   python graficar_reconstruccion.py --multi_rad                      -> rad_min..rad_max (por defecto 1..2l)
#   python graficar_reconstruccion.py --multi_rad --rad_lista 1 3 5    -> solo esos radios
# Sin --multi_rad se mantiene el comportamiento anterior (un solo RAD_SUPP, constante del script).
# ---------------------------------------------------------------------
parser.add_argument('--multi_rad', action='store_true',
                    help='graficar_reconstruccion.py: entrenar/comparar varios rad_supp a la vez')
parser.add_argument('--rad_lista', type=int, nargs='+', default=None,
                    help='lista explícita de rad_supp para --multi_rad (por defecto rad_min..rad_max)')

# ---------------------------------------------------------------------
# COMPARABILIDAD PRBM vs RBM DENSA (protocolo de entrenamiento)
# Por defecto AMBAS se entrenan con CD-k desde el dato (k = --k) y con la misma inicialización,
# para que la diferencia de error se deba a la parametrización de los pesos y no al algoritmo.
#   --init_std / --init_bias_std       inicialización de la PRBM (pesos / sesgos). Antes fija en 2.0.
#   --rbm_algoritmo cd|pcd             algoritmo de la RBM densa (antes siempre PCD)
#   --rbm_init_std / --rbm_init_bias_std   inicialización de la RBM densa; por defecto = la de la PRBM.
#     Para recuperar el protocolo anterior de la densa:  --rbm_algoritmo pcd --rbm_init_std 0.01 --rbm_init_bias_std 0
# ---------------------------------------------------------------------
parser.add_argument('--init_std', type=float, default=2.0,
                    help='desviación estándar de la inicialización de los pesos de la PRBM')
parser.add_argument('--init_bias_std', type=float, default=2.0,
                    help='desviación estándar de la inicialización de los sesgos de la PRBM')
parser.add_argument('--rbm_algoritmo', type=str, default='cd', choices=['cd', 'pcd'],
                    help="algoritmo de entrenamiento de la RBM densa: 'cd' (CD-k, como la PRBM) o 'pcd'")
parser.add_argument('--rbm_init_std', type=float, default=None,
                    help='std de los pesos de la RBM densa (por defecto, = --init_std)')
parser.add_argument('--rbm_init_bias_std', type=float, default=None,
                    help='std de los sesgos de la RBM densa (por defecto, = --init_bias_std; 0 = sesgos en cero)')

args = parser.parse_args()


def _es_primo(n):
    """Primalidad por división de prueba (n pequeño)."""
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def resolver_dimensiones(a):
    """Deriva y valida todas las dimensiones a partir de (p, l).

    Modifica `a` en sitio y añade: a.N, a.rad_max (si era None).
    Las incoherencias terminan el programa con un mensaje (parser.error),
    en vez de fallar más adelante con un error de formas de NumPy.
    """
    if a.p < 2:
        parser.error('--p debe ser >= 2')
    if a.l < 1:
        parser.error('--l debe ser >= 1')
    if not _es_primo(a.p):
        # El artículo trabaja con p primo; el código funciona igual con p
        # compuesto, pero ya no es el objeto matemático del artículo.
        print(f'AVISO: p={a.p} no es primo; el artículo supone p primo.')

    a.N = a.p ** a.l                    # lado de la imagen
    n_esperado = a.p ** (2 * a.l)       # = N*N píxeles = hojas del árbol

    if a.n_features is None:
        a.n_features = n_esperado
    elif a.n_features != n_esperado:
        parser.error(f'--n_features={a.n_features} no coincide con p^(2l)={n_esperado}')

    if a.h_features is None:
        # CORREGIDO (d): antes p**(2l+1). El paper indexa v y h por el mismo grupo G_L (#h = #v = p^L).
        a.h_features = a.n_features
    elif a.h_features % a.n_features != 0:
        # PRBM replica los pesos h_features/n_features veces (ver _mean_hiddens):
        # el cociente debe ser entero.
        parser.error(f'--h_features={a.h_features} debe ser múltiplo de n_features={a.n_features}')

    if a.h_features != a.n_features:
        print(f'AVISO: h_features={a.h_features} != n_features={a.n_features}: el paper usa #ocultas = #visibles; '
              f'con un múltiplo se replican los pesos y se añaden sesgos extra (extensión no contemplada en el paper).')

    if a.k < 1:
        parser.error('--k debe ser >= 1')
    if a.rbm_init_std is None:
        a.rbm_init_std = a.init_std
    if a.rbm_init_bias_std is None:
        a.rbm_init_bias_std = a.init_bias_std
    if min(a.init_std, a.init_bias_std, a.rbm_init_std, a.rbm_init_bias_std) < 0:
        parser.error('las desviaciones de inicialización deben ser >= 0')

    if a.es_patience < 1 or a.es_window < 2:
        parser.error('se requiere --es_patience >= 1 y --es_window >= 2')
    if a.es_min_delta < 0 or a.es_tol_var < 0:
        parser.error('--es_min_delta y --es_tol_var deben ser >= 0')
    if a.n_eval < 1 or a.eval_semillas < 1 or a.n_gibbs < 1:
        parser.error('--n_eval, --eval_semillas y --n_gibbs deben ser >= 1')
    if a.mask_lado is None:
        a.mask_lado = max(1, a.N // 3)          # por defecto un tercio del lado de la imagen
    if not (1 <= a.mask_lado < a.N):
        parser.error(f'--mask_lado debe estar entre 1 y N-1={a.N - 1}')
    if a.rad_max is None:
        a.rad_max = 2 * a.l
    if not (0 <= a.rad_min <= a.rad_max <= 2 * a.l):
        parser.error(f'se requiere 0 <= rad_min <= rad_max <= 2l={2 * a.l}')
    if a.rad_lista is not None and not all(0 <= k <= 2 * a.l for k in a.rad_lista):
        parser.error(f'--rad_lista: cada valor debe estar entre 0 y 2l={2 * a.l}')
    return a


resolver_dimensiones(args)
