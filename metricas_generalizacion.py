"""metricas_generalizacion.py  (ARCHIVO NUEVO)

Evaluación de la PRBM (y de la RBM densa) sobre dos conjuntos para separar
"aprendió lo que vio" de "generaliza":

    vistas      imágenes del split de ENTRENAMIENTO con las que se entrenó el modelo
                (las primeras --n_train de MNIST train)
    no vistas   imágenes del split de TEST oficial de MNIST (el modelo nunca las ve)

Dos tareas, ambas sobre el vector binario V que recibe el modelo (el MISMO objetivo binarizado
con el que se entrena; el error NO se mide contra la imagen en escala de grises):

    rec  reconstrucción: V -> n_gibbs pasos de Gibbs -> V'. Error = fracción de píxeles distintos
         (como V es binario coincide con el MSE por píxel).
    inp  completado: se tapa (a 0) un cuadrado central de lado --mask_lado, se aplican n_gibbs
         pasos de Gibbs y el error se mide SOLO dentro del cuadrado tapado, contra V original.

Referencias ("baselines") para saber si el número dice algo:
    ceros   predecir todo 0
    media   predecir la imagen media (umbral 0.5) de las imágenes 'vistas' evaluadas

Estadística: para cada imagen se promedia el error sobre --eval_semillas repeticiones del muestreo
de Gibbs (semillas distintas); luego se reporta media y desviación estándar sobre imágenes, y el
error estándar de la media (sem = std/sqrt(n)), que son las barras de error de las gráficas.
"""
import csv
import os

import numpy as np


def indices_subconjunto(n_pool, n_eval, aleatorio, semilla):
    """Índices de las imágenes a evaluar: las primeras n_eval, o n_eval al azar (semilla fija)."""
    n = min(int(n_eval), int(n_pool))
    if aleatorio:
        return np.sort(np.random.RandomState(semilla).choice(n_pool, n, replace=False))
    return np.arange(n)


def mascara_en_V(image2v, lado):
    """Booleano de largo n_features: True en las posiciones de V cuyo píxel cae dentro del
    cuadrado central de `lado` x `lado` (definido en el espacio de la IMAGEN, no del vector V)."""
    N = image2v.N
    lado = int(min(max(1, lado), N - 1))
    r0 = (N - lado) // 2
    m_img = np.zeros((N, N), dtype=bool)
    m_img[r0:r0 + lado, r0:r0 + lado] = True
    return np.array([m_img[int(r), int(c)] for r, c in image2v._I])


def errores_por_imagen(modelo, V, mask_V, n_gibbs, n_semillas, semilla_base=1000):
    """Devuelve (err_rec, err_inp): arrays de largo n_imagenes, promediados sobre semillas de Gibbs.

    Se fija `modelo.random_state_` antes de cada pasada para que el resultado sea reproducible
    (tanto PRBM como RBM_corregido usan self.random_state_ en gibbs()).
    """
    V = np.asarray(V, dtype=float)
    Vm = V.copy()
    Vm[:, mask_V] = 0.0                                   # versión con el hueco
    rec, inp = [], []
    for s in range(n_semillas):
        modelo.random_state_ = np.random.RandomState(semilla_base + s)
        Vr = modelo.gibbs_sampling(n_gibbs, V.copy())
        rec.append((Vr != V).mean(axis=1))                # píxeles distintos / total
        modelo.random_state_ = np.random.RandomState(semilla_base + 500 + s)
        Vi = modelo.gibbs_sampling(n_gibbs, Vm.copy())
        inp.append((Vi[:, mask_V] != V[:, mask_V]).mean(axis=1))   # solo dentro del hueco
    return np.mean(rec, axis=0), np.mean(inp, axis=0)


def baselines(V, V_ref, mask_V):
    """Errores por imagen de los dos baselines sobre el conjunto V."""
    V = np.asarray(V, dtype=float)
    media = (np.asarray(V_ref, dtype=float).mean(axis=0) > 0.5).astype(float)
    return {
        'ceros': {'rec': V.mean(axis=1), 'inp': V[:, mask_V].mean(axis=1)},
        'media': {'rec': (V != media).mean(axis=1),
                  'inp': (V[:, mask_V] != media[mask_V]).mean(axis=1)},
    }


def estad(x):
    """(media, desviación estándar, error estándar de la media) de un array 1-D."""
    x = np.asarray(x, dtype=float)
    std = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return float(x.mean()), std, std / np.sqrt(len(x))


def evaluar_todo(modelos, denso, conjuntos, V_ref, mask_V, n_gibbs, n_semillas):
    """Evalúa todos los modelos en todos los conjuntos.

    modelos   : dict {rad_supp: modelo PRBM ya cargado}
    denso     : RBM densa ya cargada, o None
    conjuntos : dict {'vistas': V, 'no_vistas': V}
    Devuelve  : res[id_modelo][conjunto]['rec'|'inp'] = array por imagen,
                con id_modelo en {k (int), 'denso', 'ceros', 'media'}
    """
    res = {}
    for k, m in modelos.items():
        res[k] = {}
        for nombre, V in conjuntos.items():
            r, i = errores_por_imagen(m, V, mask_V, n_gibbs, n_semillas)
            res[k][nombre] = {'rec': r, 'inp': i}
    if denso is not None:
        res['denso'] = {}
        for nombre, V in conjuntos.items():
            r, i = errores_por_imagen(denso, V, mask_V, n_gibbs, n_semillas)
            res['denso'][nombre] = {'rec': r, 'inp': i}
    for b in ('ceros', 'media'):
        res[b] = {nombre: baselines(V, V_ref, mask_V)[b] for nombre, V in conjuntos.items()}
    return res


def imprimir_tabla(res, radios, p, n_vistas, n_nuevas):
    """Tabla de texto: media ± std (sobre imágenes) y brecha de generalización (no vistas - vistas)."""
    def f(x):
        m, s, _ = estad(x)
        return f"{m:.4f}±{s:.4f}"

    def brecha(d, clave):
        return estad(d['no_vistas'][clave])[0] - estad(d['vistas'][clave])[0]

    print(f"\n=== Error por píxel (media±std sobre imágenes) | vistas n={n_vistas}, no vistas n={n_nuevas} ===")
    cab = f"{'modelo':<26}{'rec vistas':>16}{'rec no vistas':>16}{'brecha':>9}   {'inp vistas':>16}{'inp no vistas':>16}{'brecha':>9}"
    print(cab)
    print('-' * len(cab))
    filas = [(f"PRBM k={k} ({p ** k} pesos)", res[k]) for k in radios if k in res]
    if 'denso' in res:
        filas.append(("RBM densa", res['denso']))
    filas += [("baseline: todo ceros", res['ceros']), ("baseline: imagen media", res['media'])]
    for nombre, d in filas:
        print(f"{nombre:<26}{f(d['vistas']['rec']):>16}{f(d['no_vistas']['rec']):>16}{brecha(d, 'rec'):>+9.4f}   "
              f"{f(d['vistas']['inp']):>16}{f(d['no_vistas']['inp']):>16}{brecha(d, 'inp'):>+9.4f}")
    print("(rec = imagen completa; inp = solo la región tapada; brecha = no vistas - vistas.)")
    print("(Compara la brecha de cada modelo con la de los baselines: parte de la brecha puede deberse solo a que "
          "las imágenes de ambos conjuntos no son igual de difíciles, no a sobreajuste.)")


def guardar_csv(res, radios, p, ruta):
    """CSV con media, std y sem por modelo, conjunto y tarea."""
    os.makedirs(os.path.dirname(ruta) or '.', exist_ok=True)
    ids = [k for k in radios if k in res] + [i for i in ('denso', 'ceros', 'media') if i in res]
    with open(ruta, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['modelo', 'rad_supp', 'pesos_libres', 'conjunto', 'tarea', 'media', 'std', 'sem', 'n_imagenes'])
        for i in ids:
            for conj in ('vistas', 'no_vistas'):
                for tarea in ('rec', 'inp'):
                    x = res[i][conj][tarea]
                    m, s, e = estad(x)
                    es_k = isinstance(i, (int, np.integer))
                    w.writerow([f'PRBM' if es_k else i, i if es_k else '', p ** i if es_k else '',
                                conj, tarea, f'{m:.6f}', f'{s:.6f}', f'{e:.6f}', len(x)])
    return ruta


def graficar_generalizacion(res, radios, args, n_vistas, n_nuevas, guardar_en=None, mostrar=True):
    """Dos paneles (reconstrucción | completado). Eje x = rad_supp = log_p(# pesos libres de la PRBM).
    PRBM: una curva por conjunto (vistas azul / no vistas rojo) con barras = error estándar.
    RBM densa: línea horizontal discontinua (no depende de rad_supp; sus pesos son h*n = p^(4l)).
    Baselines: líneas punteadas grises (sobre no vistas)."""
    import matplotlib.pyplot as plt
    radios = [k for k in radios if k in res]
    azul, rojo = '#377eb8', '#e41a1c'
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, tarea, titulo in ((axes[0], 'rec', 'Reconstrucción (imagen completa)'),
                              (axes[1], 'inp', f'Completado (cuadrado tapado de {args.mask_lado}x{args.mask_lado})')):
        for conj, color, marca, nombre in (('vistas', azul, 'o', f'vistas (entrenamiento, n={n_vistas})'),
                                           ('no_vistas', rojo, 's', f'NO vistas (test, n={n_nuevas})')):
            ms = [estad(res[k][conj][tarea]) for k in radios]
            ax.errorbar(radios, [m[0] for m in ms], yerr=[m[2] for m in ms], color=color, marker=marca,
                        markersize=8, linewidth=2, capsize=4, label=f'PRBM – {nombre}')
            if 'denso' in res:
                md = estad(res['denso'][conj][tarea])
                ax.axhline(md[0], color=color, linestyle='--', linewidth=1.8, alpha=0.85,
                           label=f'RBM densa ({args.h_features * args.n_features} pesos) – {nombre.split(" (")[0]}')
        for b, estilo, etq in (('ceros', ':', 'baseline: todo ceros'), ('media', '-.', 'baseline: imagen media')):
            ax.axhline(estad(res[b]['no_vistas'][tarea])[0], color='gray', linestyle=estilo, linewidth=1.5,
                       label=f'{etq} (no vistas)')
        ax.set_xlabel(r'$\log_{%d}$(# pesos libres de la PRBM) = rad_supp' % args.p)
        ax.set_ylabel('error por píxel (fracción de píxeles distintos)')
        ax.set_title(titulo)
        ax.set_xticks(radios)
        ax.grid(True, alpha=0.4)
    axes[0].legend(fontsize=8, loc='best')
    plt.suptitle(f'Generalización: error en imágenes vistas vs no vistas (orden={args.orden}, p={args.p}, l={args.l}, '
                 f'{args.n_gibbs} paso(s) de Gibbs, {args.eval_semillas} semilla(s))', fontsize=12)
    plt.tight_layout()
    if guardar_en:
        os.makedirs(os.path.dirname(guardar_en) or '.', exist_ok=True)
        plt.savefig(guardar_en)
    if mostrar:
        plt.show()
    return fig


# =====================================================================
# Conteo y comparación del NÚMERO DE PARÁMETROS (PRBM por rad_supp vs RBM densa)
# =====================================================================
def contar_parametros_modelo(modelo):
    """Parámetros de un modelo YA CARGADO (PRBM o RBM densa), contados sobre sus arreglos.

    pesos : PRBM -> entradas no nulas de components_ (solo p^rad_supp son libres; el resto es 0 y
            no recibe gradiente); RBM densa -> components_.size (h x n, todos libres).
    sesgos: intercept_hidden_.size + intercept_visible_.size (iguales en ambas: h + n).
    total : pesos + sesgos. (Mismo criterio que EvaluadorPRBM.contar_parametros en evaluate_metrics_g.py.)
    """
    comp = np.asarray(modelo.components_)
    pesos = int(comp.size) if comp.ndim == 2 else int(np.count_nonzero(comp))
    sesgos = int(np.asarray(modelo.intercept_hidden_).size + np.asarray(modelo.intercept_visible_).size)
    return {'pesos': pesos, 'sesgos': sesgos, 'total': pesos + sesgos}


def imprimir_tabla_parametros(cuentas, radios):
    """cuentas: {k: dict} para las PRBM y opcionalmente cuentas['denso']. Imprime la comparación."""
    print("\n=== Número de parámetros por modelo ===")
    cab = f"{'modelo':<14}{'pesos libres':>14}{'sesgos':>9}{'total':>12}{'densa/este (pesos)':>20}{'densa/este (total)':>20}"
    print(cab)
    print('-' * len(cab))
    d = cuentas.get('denso')
    for k in radios:
        c = cuentas[k]
        fp = f"{d['pesos'] / c['pesos']:.1f}x" if d else '-'
        ft = f"{d['total'] / c['total']:.1f}x" if d else '-'
        print(f"{'PRBM k=%d' % k:<14}{c['pesos']:>14}{c['sesgos']:>9}{c['total']:>12}{fp:>20}{ft:>20}")
    if d:
        print(f"{'RBM densa':<14}{d['pesos']:>14}{d['sesgos']:>9}{d['total']:>12}{'1.0x':>20}{'1.0x':>20}")
    print("(los sesgos, h+n, son iguales en ambos modelos: por eso el factor sobre el TOTAL es menor que sobre los pesos)")


def guardar_csv_parametros(cuentas, radios, ruta):
    os.makedirs(os.path.dirname(ruta) or '.', exist_ok=True)
    with open(ruta, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['modelo', 'rad_supp', 'pesos_libres', 'sesgos', 'total'])
        for k in radios:
            c = cuentas[k]
            w.writerow(['PRBM', k, c['pesos'], c['sesgos'], c['total']])
        if 'denso' in cuentas:
            c = cuentas['denso']
            w.writerow(['RBM_densa', '', c['pesos'], c['sesgos'], c['total']])
    return ruta


def graficar_parametros(cuentas, res, radios, args, n_nuevas, guardar_en=None, mostrar=True):
    """Dos paneles.
    Izquierda: nº de parámetros (escala log) vs rad_supp. PRBM: pesos libres (sólido) y total con
      sesgos (discontinuo); RBM densa: líneas horizontales (pesos y total).
    Derecha: error en imágenes NO vistas (reconstrucción y completado) vs nº de pesos libres (log x).
      PRBM: un punto por rad_supp; RBM densa: una estrella en su nº de pesos. Muestra cuánto error se
      obtiene por cada orden de magnitud de parámetros."""
    import matplotlib.pyplot as plt
    radios = [k for k in radios if k in cuentas]
    azul, rojo, naranja = '#377eb8', '#e41a1c', '#ff7f00'
    d = cuentas.get('denso')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    ax = axes[0]
    ax.plot(radios, [cuentas[k]['pesos'] for k in radios], 'o-', color=azul, linewidth=2, markersize=8,
            label='PRBM – pesos libres (p^rad_supp)')
    ax.plot(radios, [cuentas[k]['total'] for k in radios], 's--', color=azul, linewidth=1.8, markersize=7,
            label='PRBM – total (pesos + sesgos)')
    if d:
        ax.axhline(d['pesos'], color=rojo, linestyle='-', linewidth=2, label=f"RBM densa – pesos ({d['pesos']:,})")
        ax.axhline(d['total'], color=rojo, linestyle='--', linewidth=1.8, label=f"RBM densa – total ({d['total']:,})")
    ax.set_yscale('log')
    ax.set_xticks(radios)
    ax.set_xlabel(r'$\log_{%d}$(# pesos libres de la PRBM) = rad_supp' % args.p)
    ax.set_ylabel('número de parámetros (escala log)')
    ax.set_title('Parámetros entrenables')
    ax.grid(True, which='both', alpha=0.4)
    ax.legend(fontsize=8, loc='best')

    ax = axes[1]
    for tarea, color, marca, nombre in (('rec', rojo, 'o', 'reconstrucción'), ('inp', naranja, '^', 'completado')):
        ms = [estad(res[k]['no_vistas'][tarea]) for k in radios if k in res]
        xs = [cuentas[k]['pesos'] for k in radios if k in res]
        ax.errorbar(xs, [m[0] for m in ms], yerr=[m[2] for m in ms], color=color, marker=marca, markersize=8,
                    linewidth=2, capsize=4, label=f'PRBM – {nombre}')
        if d and 'denso' in res:
            md = estad(res['denso']['no_vistas'][tarea])
            ax.errorbar([d['pesos']], [md[0]], yerr=[md[2]], color=color, marker='*', markersize=16,
                        capsize=4, linestyle='none', label=f'RBM densa – {nombre}')
    ax.set_xscale('log')
    ax.set_xlabel('# pesos libres (escala log)')
    ax.set_ylabel('error por píxel en imágenes NO vistas')
    ax.set_title(f'Error vs. número de pesos (no vistas, n={n_nuevas})')
    ax.grid(True, which='both', alpha=0.4)
    ax.legend(fontsize=8, loc='best')

    plt.suptitle(f'Parámetros de cada modelo (orden={args.orden}, p={args.p}, l={args.l})', fontsize=12)
    plt.tight_layout()
    if guardar_en:
        os.makedirs(os.path.dirname(guardar_en) or '.', exist_ok=True)
        plt.savefig(guardar_en)
    if mostrar:
        plt.show()
    return fig
