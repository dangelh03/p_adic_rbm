"""evaluate_metrics.py

Módulo de evaluación comparativa entre:
  - la PRBM p-ádica (``Padic_BernoulliRBM`` en PRBM.py), con compartición de
    pesos vía convolución circular restringida a una bola p-ádica de radio
    ``rad_supp``, y
  - una RBM convencional/densa (``Conventional_BernoulliRBM`` en
    RBM_corregido.py), con matriz de pesos completa.

Implementa las 4 métricas de la sección 3.3 ("Métricas de Evaluación") del
documento:

    1. Número de parámetros entrenables.
    2. Error de reconstrucción (MSE y BCE).
    3. Tiempo de entrenamiento (promedio por época y total).
    4. Uso de memoria (parámetros almacenados).

Además corrige el problema de validación detectado en
``main_PRBM_mnist_test.py``: ese script cargaba el split de TEST oficial de
MNIST (``train=False``) pero nunca lo usaba -- la "reconstrucción" se
evaluaba sobre las mismas imágenes de entrenamiento. Aquí ``preparar_datos``
usa de verdad el split de test oficial de MNIST para calcular el error de
reconstrucción sobre datos no vistos durante el entrenamiento.

Uso típico
----------
    from option import args
    from evaluate_metrics import EvaluadorPRBM

    ev = EvaluadorPRBM(args, random_state=0)
    ev.preparar_datos(n_train=400, n_test=100)

    ev.entrenar_prbm(rad_supp=3, n_iter=250, learning_rate=0.01, batch_size=50)
    ev.entrenar_rbm_convencional(n_iter=250, learning_rate=0.01, batch_size=50)

    reporte = ev.evaluar_todo(n_gibbs=1)
    ev.imprimir_reporte(reporte)

Nota sobre reproducibilidad de los tiempos: los tiempos de entrenamiento
dependen del hardware donde se corra el script, así que solo son
comparables entre sí si ambos modelos se entrenan en la misma máquina, en
la misma corrida (justamente el flujo que implementa esta clase).
"""

import time
import numpy as np
from torchvision.datasets import MNIST

# ORIGINAL: from PRBM_optimizado import Padic_BernoulliRBM  (siempre la versión vectorizada)
# CAMBIO: la clase se elige en tiempo de ejecución con --usar_prbm_original (por defecto la
#         vectorizada); ver prbm_selector.py. Se resuelve dentro de entrenar_prbm porque aquí
#         `args` solo existe como parámetro del constructor de EvaluadorPRBM.
from prbm_selector import obtener_prbm, nombre_prbm   # NUEVO: elige PRBM.py u optimizada según --usar_prbm_original
from RBM_corregido import Conventional_BernoulliRBM, construir_desde_args   # NUEVO: construir_desde_args
from TreeGen import Image2V


class EvaluadorPRBM:
    """Entrena y compara la PRBM p-ádica contra una RBM convencional,
    calculando las 4 métricas de la sección 3.3.

    Parameters
    ----------
    args : Namespace
        El objeto ``args`` de option.py (define p, l, n_features, h_features, k).
    random_state : int, default=0
        Semilla usada tanto para la partición train/test como para ambos modelos.
    """

    def __init__(self, args, random_state=0):
        self.args = args
        self.random_state = random_state
        self.image2v = Image2V(args)

        # Modelos entrenados (se llenan en entrenar_prbm / entrenar_rbm_convencional)
        self.prbm = None
        self.rbm = None

        # Datos (representación de árbol p-ádico, vectores binarios)
        self.V_train = None
        self.V_test = None
        self.n_train = None
        self.n_test = None

        # Tiempos de entrenamiento registrados por modelo
        self.tiempos = {}

    # ------------------------------------------------------------------
    # 1. Preparación de datos: usa el split de TEST oficial de MNIST
    # ------------------------------------------------------------------
    def preparar_datos(self, n_train=400, n_test=100):
        """Carga MNIST y separa train/test usando los splits OFICIALES
        de torchvision (train=True / train=False), no un recorte manual
        del mismo split de entrenamiento.

        Esto corrige el problema de main_PRBM_mnist_test.py, donde
        ``test_X``/``test_y`` se cargaban pero nunca se usaban, y la
        "validación" reutilizaba imágenes de entrenamiento.

        Parameters
        ----------
        n_train : int
            Número de imágenes de entrenamiento a usar (de dataset_train).
        n_test : int
            Número de imágenes de test a usar (de dataset_test, nunca
            vistas por el modelo durante el ajuste).
        """
        dataset_train = MNIST(root='./data', train=True, download=True)
        dataset_test = MNIST(root='./data', train=False, download=True)

        train_X = dataset_train.data.numpy()[:n_train]
        test_X = dataset_test.data.numpy()[:n_test]

        # Conversión a la representación de árbol p-ádico (vector binario V)
        self.V_train = np.array(self.image2v.img_tree_array(train_X))
        self.V_test = np.array(self.image2v.img_tree_array(test_X))

        self.n_train = self.V_train.shape[0]
        self.n_test = self.V_test.shape[0]

        print(f"[datos] train: {self.n_train} muestras (MNIST train=True) | "
              f"test: {self.n_test} muestras (MNIST train=False, no vistas en entrenamiento) | "
              f"dim. visible: {self.V_train.shape[1]}")

    # ------------------------------------------------------------------
    # 2. Entrenamiento de la PRBM p-ádica
    # ------------------------------------------------------------------
    def entrenar_prbm(self, rad_supp, n_iter=250, learning_rate=0.01,
                       batch_size=50, verbose=True):
        """Entrena Padic_BernoulliRBM sobre self.V_train.

        Registra el tiempo total de entrenamiento. El "tiempo promedio por
        época" se reporta como total/n_iter: PRBM.fit() no expone
        actualmente un arreglo con el tiempo de CADA época por separado
        (solo lo imprime por consola), así que medir desde afuera con
        total/n_iter es la forma de obtener esa cifra sin modificar
        PRBM.py. Si se necesitara el tiempo por época de forma exacta
        (por ejemplo, para graficar variabilidad entre épocas en vez de
        un promedio), habría que agregar ``self.epoch_times = []`` dentro
        del bucle ``for iteration in range(...)`` de PRBM.fit() -- ver
        observaciones al final del mensaje.
        """
        if self.V_train is None:
            raise RuntimeError("Ejecuta preparar_datos() antes de entrenar.")

        # ORIGINAL: self.prbm = Padic_BernoulliRBM(   -> clase fija
        self.prbm = obtener_prbm(self.args)(   # CAMBIO: clase según --usar_prbm_original
            random_state=self.random_state,
            verbose=verbose,
            learning_rate=learning_rate,
            n_iter=n_iter,
            n_components=self.args.n_features,   # unidades visibles (ver nota de nombres en PRBM.py)
            h_components=self.args.h_features,    # unidades ocultas
            batch_size=batch_size,
            rad_supp=rad_supp,
            args=self.args,
        )

        t0 = time.time()
        self.prbm.fit(self.V_train)
        t1 = time.time()

        self.tiempos['prbm'] = {
            'total': t1 - t0,
            'promedio_por_epoca': (t1 - t0) / n_iter,
            'n_iter': n_iter,
            'rad_supp': rad_supp,
        }
        return self.prbm

    # ------------------------------------------------------------------
    # 3. Entrenamiento de la RBM convencional (baseline denso)
    # ------------------------------------------------------------------
    def entrenar_rbm_convencional(self, n_iter=250, learning_rate=0.01,
                                   batch_size=50, verbose=True):
        """Entrena Conventional_BernoulliRBM sobre self.V_train, usando el
        mismo número de unidades ocultas que la PRBM (h_features), para que
        la comparación de parámetros/tiempo/memoria sea justa (misma
        capacidad de la capa oculta, misma dimensión visible, mismos datos).
        """
        if self.V_train is None:
            raise RuntimeError("Ejecuta preparar_datos() antes de entrenar.")

        # CAMBIO: antes Conventional_BernoulliRBM(...) con PCD e init 0.01 fijos. Ahora se crea con el MISMO
        # protocolo que la PRBM (CD-k con --k, y la inicialización de option.py: --rbm_algoritmo,
        # --rbm_init_std, --rbm_init_bias_std) y registrando pl_history, para que sean comparables.
        self.rbm = construir_desde_args(self.args, n_iter=n_iter, learning_rate=learning_rate,
                                        batch_size=batch_size, verbose=verbose,
                                        random_state=self.random_state, registrar_pl=True)

        t0 = time.time()
        self.rbm.fit(self.V_train)
        t1 = time.time()

        self.tiempos['rbm'] = {
            'total': t1 - t0,
            'promedio_por_epoca': (t1 - t0) / n_iter,
            'n_iter': n_iter,
        }
        return self.rbm

    # ------------------------------------------------------------------
    # Barrido sobre varios valores de rad_supp (reemplaza el propósito de
    # main_PRBM_mnist_iter6.py, pero calculando además las 4 métricas de
    # la sección 3.3 y evaluando sobre el split de test real, no sobre
    # las mismas imágenes de entrenamiento)
    # ------------------------------------------------------------------
    def entrenar_prbm_barrido(self, rad_supp_list, n_iter=250, learning_rate=0.01,
                               batch_size=50, verbose=True):
        """Entrena una PRBM distinta para cada valor de rad_supp en
        ``rad_supp_list`` y guarda, para cada una: la curva de convergencia
        (pseudo-verosimilitud por época), los tiempos, el conteo de
        parámetros, el uso de memoria y el error de reconstrucción sobre
        self.V_test.

        Los resultados quedan en ``self.barrido`` (dict indexado por
        rad_supp), que es lo que consumen los métodos ``graficar_*``.
        Si ya entrenaste una RBM convencional con
        ``entrenar_rbm_convencional()``, sus métricas se usan como línea
        de referencia horizontal en las gráficas (no depende de rad_supp).
        """
        self.barrido = {}
        for k in rad_supp_list:
            print(f"\n--- Entrenando rad_supp={k} (p^{k}={self.args.p**k} pesos libres) ---")
            modelo = self.entrenar_prbm(rad_supp=k, n_iter=n_iter,
                                         learning_rate=learning_rate,
                                         batch_size=batch_size, verbose=verbose)
            self.barrido[k] = {
                'modelo': modelo,  # se guarda el objeto completo para poder reconstruir después sin reentrenar
                'pl_history': list(getattr(modelo, 'pl_history', [])),
                'tiempos': dict(self.tiempos['prbm']),
                'parametros': self.contar_parametros()['prbm'],
                'memoria': self.uso_memoria()['prbm'],
                'error': self.error_reconstruccion(modelo, n_gibbs=1),
            }
        return self.barrido

    # ------------------------------------------------------------------
    # Métrica 1: Número de parámetros entrenables
    # ------------------------------------------------------------------
    def contar_parametros(self):
        """Cuenta los parámetros REALMENTE entrenables de cada modelo.

        Para la PRBM: gracias al mecanismo de compartición de pesos
        (rad_supp), solo p**rad_supp de las n_components entradas de
        ``components_`` son distintas de cero y reciben gradiente; el
        resto permanece en cero durante todo el entrenamiento (tanto la
        inicialización como la actualización hacen zero-padding al mismo
        tamaño). En vez de asumir ciegamente p**rad_supp, se cuenta con
        ``np.count_nonzero`` para que la métrica sea robusta y auto-verificable.

        Para la RBM convencional: todos los pesos de la matriz densa
        (h_components x n_features) son libres.
        """
        resultados = {}

        if self.prbm is not None:
            pesos_activos = int(np.count_nonzero(self.prbm.components_))
            n_bias_h = self.prbm.intercept_hidden_.size
            n_bias_v = self.prbm.intercept_visible_.size
            resultados['prbm'] = {
                'pesos_libres': pesos_activos,
                'bias_ocultos': n_bias_h,
                'bias_visibles': n_bias_v,
                'total': pesos_activos + n_bias_h + n_bias_v,
            }

        if self.rbm is not None:
            n_pesos = self.rbm.components_.size  # h_components x n_features, denso
            n_bias_h = self.rbm.intercept_hidden_.size
            n_bias_v = self.rbm.intercept_visible_.size
            resultados['rbm'] = {
                'pesos_libres': n_pesos,
                'bias_ocultos': n_bias_h,
                'bias_visibles': n_bias_v,
                'total': n_pesos + n_bias_h + n_bias_v,
            }

        if 'prbm' in resultados and 'rbm' in resultados:
            resultados['factor_reduccion'] = (
                resultados['rbm']['total'] / resultados['prbm']['total']
            )

        return resultados

    # ------------------------------------------------------------------
    # Métrica 2: Error de reconstrucción (MSE y BCE) sobre TEST
    # ------------------------------------------------------------------
    @staticmethod
    def _mse(original, reconstruida):
        return float(np.mean((original - reconstruida) ** 2))

    @staticmethod
    def _bce(original, reconstruida, eps=1e-7):
        """Entropía Cruzada Binaria promedio por píxel.

        Se recorta (clip) la reconstrucción a [eps, 1-eps] para evitar
        log(0). Como la reconstrucción por Gibbs sampling ya viene
        binarizada (0/1 exactos, no probabilidades), la BCE con clipping
        se satura en los extremos -- es matemáticamente válida, pero en la
        práctica se comporta de forma similar a una versión reescalada del
        MSE. Ver la nota en ``reconstruccion_probabilistica`` más abajo
        para una alternativa más informativa.
        """
        p = np.clip(reconstruida, eps, 1 - eps)
        return float(-np.mean(
            original * np.log(p) + (1 - original) * np.log(1 - p)
        ))

    def error_reconstruccion(self, modelo, n_gibbs=1):
        """Reconstruye self.V_test con `modelo` mediante n_gibbs pasos de
        Gibbs sampling y calcula MSE/BCE contra las imágenes de TEST
        originales (self.V_test), que el modelo nunca vio durante el
        entrenamiento -- a diferencia de main_PRBM_mnist_test.py.
        """
        if self.V_test is None:
            raise RuntimeError("Ejecuta preparar_datos() antes de evaluar.")

        V_test = np.array(self.V_test, dtype=float)
        V_recon = modelo.gibbs_sampling(n_gibbs, V_test.copy()).astype(float)

        return {
            'mse': self._mse(V_test, V_recon),
            'bce': self._bce(V_test, V_recon),
            'n_gibbs': n_gibbs,
        }

    # ------------------------------------------------------------------
    # Métrica 3: Tiempo de entrenamiento
    # ------------------------------------------------------------------
    def tiempo_entrenamiento(self):
        return self.tiempos

    # ------------------------------------------------------------------
    # Métrica 4: Uso de memoria
    # ------------------------------------------------------------------
    def uso_memoria(self):
        """Compara la memoria (en bytes) requerida para los parámetros de
        cada modelo.

        Para la PRBM se reportan DOS cifras, porque son conceptualmente
        distintas:

        - 'memoria_actual_bytes': lo que ``components_`` ocupa TAL COMO
          ESTÁ IMPLEMENTADO hoy (usa ``.nbytes``): un vector denso de
          longitud n_components, aunque casi todas sus entradas sean cero.
          Con la implementación actual de PRBM.py, el mecanismo de
          compartición de pesos reduce los PARÁMETROS ENTRENABLES, pero
          NO reduce automáticamente la memoria almacenada, porque
          ``components_.resize(n_components)`` rellena con ceros hasta el
          tamaño completo en vez de guardar solo el soporte activo.

        - 'memoria_optima_bytes': la memoria que se necesitaría SI se
          almacenara únicamente el soporte activo (p**rad_supp pesos) de
          forma explícita (p.ej. como un array corto + la lógica de
          "roll" para reconstruir el kernel circulante al vuelo, que de
          hecho ya es como se USA components_ en _mean_hiddens/_fit).
          Aprovechar esto realmente en memoria requeriría modificar
          PRBM.py para no hacer resize() al tamaño completo -- ver
          observaciones al final del mensaje.
        """
        resultados = {}

        if self.prbm is not None:
            comp = self.prbm.components_
            n_activos = int(np.count_nonzero(comp))
            bytes_bias = (self.prbm.intercept_hidden_.nbytes +
                          self.prbm.intercept_visible_.nbytes)
            resultados['prbm'] = {
                'memoria_actual_bytes': int(comp.nbytes + bytes_bias),
                'memoria_optima_bytes': int(n_activos * comp.itemsize + bytes_bias),
            }

        if self.rbm is not None:
            comp = self.rbm.components_
            bytes_bias = (self.rbm.intercept_hidden_.nbytes +
                          self.rbm.intercept_visible_.nbytes)
            resultados['rbm'] = {
                'memoria_actual_bytes': int(comp.nbytes + bytes_bias),
            }

        if 'prbm' in resultados and 'rbm' in resultados:
            resultados['factor_ahorro_actual'] = (
                resultados['rbm']['memoria_actual_bytes'] /
                resultados['prbm']['memoria_actual_bytes']
            )
            resultados['factor_ahorro_optimo'] = (
                resultados['rbm']['memoria_actual_bytes'] /
                resultados['prbm']['memoria_optima_bytes']
            )

        return resultados

    # ------------------------------------------------------------------
    # Orquestador: corre las 4 métricas y arma un único reporte (dict)
    # ------------------------------------------------------------------
    def evaluar_todo(self, n_gibbs=1):
        reporte = {
            'parametros': self.contar_parametros(),
            'tiempos': self.tiempo_entrenamiento(),
            'memoria': self.uso_memoria(),
        }
        if self.prbm is not None:
            reporte['error_prbm'] = self.error_reconstruccion(self.prbm, n_gibbs)
        if self.rbm is not None:
            reporte['error_rbm'] = self.error_reconstruccion(self.rbm, n_gibbs)
        return reporte

    # ------------------------------------------------------------------
    # Reporte legible en consola
    # ------------------------------------------------------------------
    def imprimir_reporte(self, reporte):
        print("\n===== REPORTE DE MÉTRICAS (sección 3.3) =====")

        print("\n-- 1. Parámetros entrenables --")
        for modelo, datos in reporte['parametros'].items():
            if isinstance(datos, dict):
                print(f"  {modelo}: {datos['total']:,} parámetros "
                      f"(pesos={datos['pesos_libres']:,}, "
                      f"bias_h={datos['bias_ocultos']:,}, "
                      f"bias_v={datos['bias_visibles']:,})")
        if 'factor_reduccion' in reporte['parametros']:
            print(f"  Factor de reducción (RBM/PRBM): "
                  f"{reporte['parametros']['factor_reduccion']:.1f}x")

        print("\n-- 2. Error de reconstrucción (test, no visto en entrenamiento) --")
        if 'error_prbm' in reporte:
            e = reporte['error_prbm']
            print(f"  PRBM:             MSE={e['mse']:.4f}  BCE={e['bce']:.4f}  "
                  f"({e['n_gibbs']} paso(s) de Gibbs)")
        if 'error_rbm' in reporte:
            e = reporte['error_rbm']
            print(f"  RBM convencional: MSE={e['mse']:.4f}  BCE={e['bce']:.4f}  "
                  f"({e['n_gibbs']} paso(s) de Gibbs)")

        print("\n-- 3. Tiempo de entrenamiento --")
        for modelo, t in reporte['tiempos'].items():
            print(f"  {modelo}: total={t['total']:.2f}s | "
                  f"promedio/época={t['promedio_por_epoca']:.4f}s "
                  f"(sobre {t['n_iter']} épocas)")

        print("\n-- 4. Uso de memoria --")
        for modelo, m in reporte['memoria'].items():
            if modelo == 'prbm':
                print(f"  PRBM (actual, denso con padding de ceros): "
                      f"{m['memoria_actual_bytes']/1024:.1f} KB")
                print(f"  PRBM (óptimo, solo soporte activo):        "
                      f"{m['memoria_optima_bytes']/1024:.1f} KB")
            elif modelo == 'rbm':
                print(f"  RBM convencional:                          "
                      f"{m['memoria_actual_bytes']/1024:.1f} KB")
        if 'factor_ahorro_actual' in reporte['memoria']:
            print(f"  Ahorro de memoria (con la implementación actual): "
                  f"{reporte['memoria']['factor_ahorro_actual']:.2f}x")
            print(f"  Ahorro de memoria (óptimo, soporte activo):       "
                  f"{reporte['memoria']['factor_ahorro_optimo']:.2f}x")


    # ------------------------------------------------------------------
    # Gráfico 1: curvas de convergencia (pseudo-verosimilitud) por rad_supp
    # ------------------------------------------------------------------
    def graficar_convergencia(self, guardar_en=None):
        """Curvas de convergencia de la PRBM, una por cada rad_supp
        entrenado con entrenar_prbm_barrido(). Sustituye el gráfico que
        hacía main_PRBM_mnist_iter6.py al final del script.
        """
        import matplotlib.pyplot as plt

        if not getattr(self, 'barrido', None):
            raise RuntimeError("Ejecuta entrenar_prbm_barrido() antes de graficar la convergencia.")

        ks = sorted(self.barrido.keys())
        colores = plt.cm.viridis(np.linspace(0, 1, len(ks)))

        plt.figure(figsize=(10, 6))
        for color, k in zip(colores, ks):
            pl = self.barrido[k]['pl_history']
            if not pl:
                continue  # si verbose=False no se calculó pl_history
            t_total = self.barrido[k]['tiempos']['total']
            plt.plot(range(1, len(pl) + 1), pl, color=color,
                     label=f"rad_supp={k} (p^{k}={self.args.p**k} pesos, {t_total:.0f}s)")

        if self.rbm is not None and getattr(self.rbm, 'pl_history', None):   # NUEVO: curva de la RBM densa
            plt.plot(range(1, len(self.rbm.pl_history) + 1), self.rbm.pl_history, color='black', linestyle='--',
                     linewidth=2, label=f"RBM densa ({self.args.h_features * self.args.n_features:,} pesos)")
        plt.xlabel('Iteración (época)')
        plt.ylabel('Pseudo-verosimilitud')
        plt.title('Convergencia de la PRBM por radio de soporte p-ádico')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        if guardar_en:
            plt.savefig(guardar_en)
        plt.show()

    # ------------------------------------------------------------------
    # Gráfico 2: las 4 métricas de la sección 3.3 en función de rad_supp,
    # comparadas contra la RBM convencional (línea horizontal de referencia,
    # ya que esta no depende de rad_supp)
    # ------------------------------------------------------------------
    def graficar_metricas_vs_radio(self, guardar_en=None):
        import matplotlib.pyplot as plt

        if not getattr(self, 'barrido', None):
            raise RuntimeError("Ejecuta entrenar_prbm_barrido() antes de graficar las métricas.")

        ks = sorted(self.barrido.keys())
        params = [self.barrido[k]['parametros']['total'] for k in ks]
        mse = [self.barrido[k]['error']['mse'] for k in ks]
        tiempos_totales = [self.barrido[k]['tiempos']['total'] for k in ks]
        memoria_actual = [self.barrido[k]['memoria']['memoria_actual_bytes'] / 1024 for k in ks]
        memoria_optima = [self.barrido[k]['memoria']['memoria_optima_bytes'] / 1024 for k in ks]

        # Referencias de la RBM convencional (constantes, no dependen de rad_supp)
        rbm_params = rbm_mse = rbm_tiempo = rbm_memoria = None
        if self.rbm is not None:
            rbm_params = self.contar_parametros()['rbm']['total']
            rbm_mse = self.error_reconstruccion(self.rbm)['mse']
            rbm_tiempo = self.tiempos.get('rbm', {}).get('total')
            rbm_memoria = self.uso_memoria()['rbm']['memoria_actual_bytes'] / 1024

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        ax = axes[0, 0]
        ax.plot(ks, params, 'o-', color='#377eb8', label='PRBM')
        if rbm_params is not None:
            ax.axhline(rbm_params, color='#e41a1c', linestyle='--', label='RBM convencional')
        ax.set_yscale('log')
        ax.set_xlabel('rad_supp'); ax.set_ylabel('Parámetros entrenables (escala log)')
        ax.set_title('1. Parámetros entrenables'); ax.legend(); ax.grid(True)

        ax = axes[0, 1]
        ax.plot(ks, mse, 'o-', color='#377eb8', label='PRBM')
        if rbm_mse is not None:
            ax.axhline(rbm_mse, color='#e41a1c', linestyle='--', label='RBM convencional')
        ax.set_xlabel('rad_supp'); ax.set_ylabel('MSE de reconstrucción (test)')
        ax.set_title('2. Error de reconstrucción'); ax.legend(); ax.grid(True)

        ax = axes[1, 0]
        ax.plot(ks, tiempos_totales, 'o-', color='#377eb8', label='PRBM')
        if rbm_tiempo is not None:
            ax.axhline(rbm_tiempo, color='#e41a1c', linestyle='--', label='RBM convencional')
        ax.set_xlabel('rad_supp'); ax.set_ylabel('Tiempo total de entrenamiento (s)')
        ax.set_title('3. Tiempo de entrenamiento'); ax.legend(); ax.grid(True)

        ax = axes[1, 1]
        ax.plot(ks, memoria_actual, 'o-', color='#377eb8', label='PRBM (actual, denso)')
        #ax.plot(ks, memoria_optima, 's--', color='#4daf4a', label='PRBM (óptimo, soporte activo)')
        if rbm_memoria is not None:
            ax.axhline(rbm_memoria, color='#e41a1c', linestyle='--', label='RBM convencional')
        ax.set_yscale('log')
        ax.set_xlabel('rad_supp'); ax.set_ylabel('Memoria (KB, escala log)')
        ax.set_title('4. Uso de memoria'); ax.legend(); ax.grid(True)

        plt.suptitle('Métricas de evaluación vs. radio de soporte p-ádico (sección 3.3)', fontsize=14)
        plt.tight_layout()
        if guardar_en:
            plt.savefig(guardar_en)
        plt.show()

    # ------------------------------------------------------------------
    # Gráfico 3: comparación cualitativa de reconstrucciones
    # (original | PRBM | RBM convencional), sobre imágenes de TEST
    # ------------------------------------------------------------------
    def graficar_reconstrucciones(self, n_ejemplos=8, n_gibbs=1, guardar_en=None, rad_supp=None):
        """Cuadrícula con la imagen original de test y su reconstrucción
        por cada modelo entrenado.

        Parameters
        ----------
        rad_supp : int o None, default=None
            Qué modelo de PRBM usar para la reconstrucción:
            - Si es ``None`` (default), usa ``self.prbm`` -- es decir, el
              ÚLTIMO modelo entrenado. Si vienes de ``entrenar_prbm_barrido``,
              esto corresponde al ÚLTIMO valor de la lista de rad_supp que
              barriste, no necesariamente el que te interesa mostrar.
            - Si pasas un entero (p.ej. ``rad_supp=3``), usa el modelo
              guardado en ``self.barrido[rad_supp]['modelo']`` -- requiere
              haber corrido ``entrenar_prbm_barrido`` incluyendo ese valor,
              y que ese diccionario tenga la clave ``'modelo'`` (ver nota en
              ``entrenar_prbm_barrido``). No vuelve a entrenar nada.
        """
        import matplotlib.pyplot as plt

        if self.V_test is None:
            raise RuntimeError("Ejecuta preparar_datos() antes de graficar reconstrucciones.")

        # Selección explícita del modelo PRBM a usar
        if rad_supp is None:
            modelo_prbm = self.prbm
            etiqueta_prbm = 'PRBM'
        else:
            if not getattr(self, 'barrido', None) or rad_supp not in self.barrido:
                raise RuntimeError(
                    f"No hay un modelo guardado para rad_supp={rad_supp}. "
                    f"Ejecuta entrenar_prbm_barrido(...) incluyendo ese valor."
                )
            if 'modelo' not in self.barrido[rad_supp]:
                raise RuntimeError(
                    "self.barrido no guarda el objeto del modelo (versión antigua de "
                    "entrenar_prbm_barrido). Agrega 'modelo': modelo al diccionario "
                    "dentro de entrenar_prbm_barrido para poder usar este parámetro."
                )
            modelo_prbm = self.barrido[rad_supp]['modelo']
            etiqueta_prbm = f'PRBM (rad_supp={rad_supp})'

        n = min(n_ejemplos, self.V_test.shape[0])
        V = np.array(self.V_test[:n], dtype=float)

        columnas = ['Original']
        imgs_por_columna = [[self.image2v.V2image(v) for v in V]]

        if modelo_prbm is not None:
            V_recon = modelo_prbm.gibbs_sampling(n_gibbs, V.copy())
            columnas.append(etiqueta_prbm)
            imgs_por_columna.append([self.image2v.V2image(v) for v in V_recon])

        if self.rbm is not None:
            V_recon_rbm = self.rbm.gibbs_sampling(n_gibbs, V.copy())
            columnas.append('RBM convencional')
            imgs_por_columna.append([self.image2v.V2image(v) for v in V_recon_rbm])

        n_cols = len(columnas)
        fig, axes = plt.subplots(n, n_cols, figsize=(2 * n_cols, 2 * n))
        axes = np.array(axes).reshape(n, n_cols)  # normaliza forma si n==1 o n_cols==1

        for fila in range(n):
            for col in range(n_cols):
                ax = axes[fila, col]
                ax.imshow(imgs_por_columna[col][fila], cmap=plt.cm.gray_r, interpolation='nearest')
                ax.set_xticks(()); ax.set_yticks(())
                if fila == 0:
                    ax.set_title(columnas[col])

        plt.suptitle(f'Reconstrucción sobre {n} imágenes de TEST ({n_gibbs} paso(s) de Gibbs)')
        plt.tight_layout()
        if guardar_en:
            plt.savefig(guardar_en)
        plt.show()


    # ------------------------------------------------------------------
    # NUEVO: reconstrucciones en PARALELO para varios rad_supp (modo --multi_rad)
    # ------------------------------------------------------------------
    def graficar_reconstrucciones_multi_radio(self, rad_supp_list=None, n_ejemplos=8, n_gibbs=1, guardar_en=None):
        """Cuadrícula con la imagen original de test y, EN PARALELO, la reconstrucción de la RBM
        convencional (si fue entrenada) y de la PRBM de cada rad_supp de ``rad_supp_list``.

        Requiere haber corrido ``entrenar_prbm_barrido`` (usa los modelos guardados en
        ``self.barrido[k]['modelo']``; no reentrena nada). Todas las columnas reconstruyen LAS
        MISMAS imágenes de test, así que se pueden comparar fila a fila. El título de cada columna
        incluye el error por píxel (fracción de píxeles distintos de la imagen binaria original)
        medido sobre las ``n_ejemplos`` imágenes mostradas. Además imprime una tabla con ese error
        y con el MSE/BCE sobre TODO el conjunto de test que calculó ``entrenar_prbm_barrido``.

        Parameters
        ----------
        rad_supp_list : iterable de int o None
            Radios a mostrar. Si es None, todos los de ``self.barrido`` (ordenados).
        """
        import matplotlib.pyplot as plt

        if self.V_test is None:
            raise RuntimeError("Ejecuta preparar_datos() antes de graficar reconstrucciones.")
        if not getattr(self, 'barrido', None):
            raise RuntimeError("Ejecuta entrenar_prbm_barrido(...) antes de graficar varios radios.")
        radios = sorted(self.barrido.keys()) if rad_supp_list is None else list(rad_supp_list)
        faltan = [k for k in radios if k not in self.barrido or 'modelo' not in self.barrido[k]]
        if faltan:
            raise RuntimeError(f"No hay modelo guardado para rad_supp={faltan}. "
                               f"Inclúyelos en entrenar_prbm_barrido(...).")

        n = min(n_ejemplos, self.V_test.shape[0])
        V = np.array(self.V_test[:n], dtype=float)

        def err_px(recon):                       # fracción de píxeles distintos de la imagen binaria
            return float((np.asarray(recon, dtype=float) != V).mean())

        columnas = ['Original']
        imgs_por_columna = [[self.image2v.V2image(v) for v in V]]
        filas_tabla = []                         # (nombre, pesos, err_px, mse_test, bce_test)

        if self.rbm is not None:
            rec = self.rbm.gibbs_sampling(n_gibbs, V.copy())
            e = err_px(rec)
            columnas.append(f'RBM densa\nerr px={e:.3f}')
            imgs_por_columna.append([self.image2v.V2image(v) for v in rec])
            ed = self.error_reconstruccion(self.rbm, n_gibbs=n_gibbs)
            filas_tabla.append(('RBM densa', self.args.h_features * self.args.n_features, e, ed['mse'], ed['bce']))

        for k in radios:
            modelo = self.barrido[k]['modelo']
            rec = modelo.gibbs_sampling(n_gibbs, V.copy())
            e = err_px(rec)
            columnas.append(f'PRBM k={k}\n({self.args.p ** k} pesos)\nerr px={e:.3f}')
            imgs_por_columna.append([self.image2v.V2image(v) for v in rec])
            er = self.error_reconstruccion(modelo, n_gibbs=n_gibbs)
            filas_tabla.append((f'PRBM k={k}', self.args.p ** k, e, er['mse'], er['bce']))

        print(f"\n=== Reconstrucción en paralelo ({n} imágenes mostradas; MSE/BCE sobre {self.V_test.shape[0]} de test) ===")
        print(f"{'modelo':<14}{'pesos libres':>14}{'err px (mostradas)':>20}{'MSE test':>11}{'BCE test':>11}")
        for nombre, pesos, e, mse, bce in filas_tabla:
            print(f"{nombre:<14}{pesos:>14}{e:>20.4f}{mse:>11.4f}{bce:>11.4f}")

        n_cols = len(columnas)
        fig, axes = plt.subplots(n, n_cols, figsize=(1.9 * n_cols, 1.9 * n + 0.8))
        axes = np.array(axes).reshape(n, n_cols)
        for fila in range(n):
            for col in range(n_cols):
                ax = axes[fila, col]
                ax.imshow(imgs_por_columna[col][fila], cmap=plt.cm.gray_r, interpolation='nearest')
                ax.set_xticks(()); ax.set_yticks(())
                if fila == 0:
                    ax.set_title(columnas[col], fontsize=8)
        plt.suptitle(f'Reconstrucción en paralelo sobre {n} imágenes de TEST ({n_gibbs} paso(s) de Gibbs)')
        plt.tight_layout()
        if guardar_en:
            plt.savefig(guardar_en)
        plt.show()


# ==========================================================================
# Ejemplo de uso end-to-end
# ==========================================================================
if __name__ == "__main__":
    from option import args

    """
    
    Hiperparámetros:
        epochs:250
        batch:50
        lr:0.01
        
    """
    N_ITER = 250          # bájalo si solo quieres probar que el flujo corre
    RAD_SUPP_LIST = range(1, 7)   # k = 1..6, como en main_PRBM_mnist_iter6.py
    N_TRAIN = 400
    N_TEST = 100

    ev = EvaluadorPRBM(args, random_state=0)
    ev.preparar_datos(n_train=N_TRAIN, n_test=N_TEST)

    # Baseline: una sola RBM convencional (no depende de rad_supp)
    ev.entrenar_rbm_convencional(n_iter=N_ITER, learning_rate=0.01,
                                  batch_size=50, verbose=True)

    # Barrido de la PRBM sobre varios radios de soporte p-ádico
    ev.entrenar_prbm_barrido(RAD_SUPP_LIST, n_iter=N_ITER, learning_rate=0.01,
                              batch_size=50, verbose=True)

    # Reporte de texto para el último rad_supp entrenado (self.prbm)
    ev.imprimir_reporte(ev.evaluar_todo(n_gibbs=1))

    # Gráficas
    ev.graficar_convergencia(guardar_en='./saved_models/convergencia_por_radio.png')
    ev.graficar_metricas_vs_radio(guardar_en='./saved_models/metricas_vs_radio.png')

    # Reconstrucción con un rad_supp específico del barrido (no el último por defecto)
    ev.graficar_reconstrucciones(n_ejemplos=8, n_gibbs=1, rad_supp=4,
                                  guardar_en='./saved_models/reconstrucciones_rad3.png')
