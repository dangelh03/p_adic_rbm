"""prbm_selector.py  (ARCHIVO NUEVO)

Elige qué implementación del PRBM se usa, según el flag --usar_prbm_original de option.py:

    sin flag (por defecto)      -> PRBM_optimizado.Padic_BernoulliRBM  (vectorizada, rápida)
    con --usar_prbm_original    -> PRBM.Padic_BernoulliRBM             (original, bucles de Python)

Ambas clases tienen la misma interfaz y dan el mismo resultado salvo redondeo de coma flotante,
así que el flag solo cambia la VELOCIDAD y permite auditar resultados contra la versión
original. Uso en los scripts:

    from option import args
    from prbm_selector import obtener_prbm
    Padic_BernoulliRBM = obtener_prbm(args)      # luego se usa igual que antes
"""

_avisado = False   # para imprimir el aviso de implementación una sola vez por ejecución


def nombre_prbm(args):
    """Texto corto de la implementación elegida ('original' u 'optimizada')."""
    return "original" if getattr(args, "usar_prbm_original", False) else "optimizada"


def obtener_prbm(args):
    """Devuelve la CLASE Padic_BernoulliRBM de la implementación elegida.

    El import es tardío (dentro de la función) para que PRBM.py solo se cargue si se pide
    explícitamente con --usar_prbm_original.
    """
    global _avisado
    if getattr(args, "usar_prbm_original", False):
        from PRBM import Padic_BernoulliRBM
        archivo = "PRBM.py (ORIGINAL, lenta)"
    else:
        from PRBM_optimizado import Padic_BernoulliRBM
        archivo = "PRBM_optimizado.py (vectorizada)"
    if not _avisado:
        print(f"[prbm_selector] Implementación del PRBM: {archivo}")
        _avisado = True
    return Padic_BernoulliRBM
