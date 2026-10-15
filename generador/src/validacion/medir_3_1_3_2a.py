"""Fase 4 (docs/roadmap_correccion.md, items 3.1 y 3.2(a), hallazgos B3 y B4-T5): mide, sobre
un dataset ya generado, si las senales que motivaban ambos items justifican un cambio de
contrato. Solo lee eventos-features + ground truth; no toca el generador ni los Jobs.

- B3 (T2): tasa de cada senal observable de proveedor_fantasma en compras T2 vs. legitimas.
- B4 (T5): cuantos compradores cambian de limite_credito a lo largo del horizonte y que
  fraccion de ellos son de bust_out (1.0 = marca pura a nivel de entidad), con los factores
  de cambio observados (un factor constante es una segunda huella).

Uso:
    python -m src.validacion.medir_3_1_3_2a <dir_dataset> <salida.json>
"""
import json, sys, collections
d, salida = sys.argv[1], sys.argv[2]
gt = {}
for l in open(d+'/eventos-ground-truth.jsonl', encoding='utf8'):
    g = json.loads(l); gt[g['event_id']] = g
ev = [json.loads(l) for l in open(d+'/eventos-features.jsonl', encoding='utf8')]
ev.sort(key=lambda e: e['timestamp'])
def tip(e):
    g = gt.get(e['event_id']); return g['tipologia'] if g and g['es_fraude_real'] else None
def tipany(e):
    g = gt.get(e['event_id']); return g['tipologia'] if g else None
compras = [e for e in ev if e['event_type']=='compra']
def _pais(e): return e['geo']['pais_cuenta_destino'] != e['geo']['pais_proveedor']
t2 = [e for e in compras if tip(e)=='proveedor_fantasma']; leg = [e for e in compras if tip(e) is None]
out = {'dataset': json.load(open(d+'/manifest.json',encoding='utf8')).get('huella_config'), 'n_eventos': len(ev),
       'n_compras': len(compras), 'n_compras_T2': len(t2), 'B3_T2': {}, 'B4_T5': {}}
for nombre, f in [('cuenta_compartida_n_ge_1', lambda e: e['proveedor']['cuenta_compartida_n']>=1),
                  ('atributos_compartidos_comprador_proveedor_ge_1', lambda e: e['grafo']['atributos_compartidos_n']>=1),
                  ('pais_cuenta_distinto_pais_proveedor', lambda e: e['geo']['pais_cuenta_destino']!=e['geo']['pais_proveedor']),
                  ('sin_oc', lambda e: not e['documento']['tiene_oc_asociada']),
                  ('antiguedad_lt_90', lambda e: e['proveedor']['antiguedad_dias']<90),
                  # combinaciones: la senal de pais de cuenta no debe volverse pura al cruzarla con
                  # las otras senales de T2 (proveedor nuevo, cuenta nunca cambiada)
                  ('pais_distinto_y_antiguedad_lt_90', lambda e: _pais(e) and e['proveedor']['antiguedad_dias']<90),
                  ('pais_distinto_y_antiguedad_lt_90_y_nunca_cambio_cuenta',
                   lambda e: _pais(e) and e['proveedor']['antiguedad_dias']<90
                   and e['proveedor']['dias_desde_cambio_cuenta_destino'] is None)]:
    n1 = sum(1 for e in t2 if f(e)); n0 = sum(1 for e in leg if f(e))
    # nivel proveedor: cuantos proveedores distintos disparan la senal (un fantasma factura varias
    # veces; la precision por evento puede sobreestimar cuantas entidades legitimas la comparten)
    p1 = len({e['proveedor_id'] for e in t2 if f(e)}); p0 = len({e['proveedor_id'] for e in leg if f(e)})
    out['B3_T2'][nombre] = {'tasa_T2': round(n1/max(1,len(t2)),4), 'tasa_legit': round(n0/max(1,len(leg)),4),
                           'precision': round(n1/max(1,n1+n0),4), 'n_T2': n1, 'n_legit': n0,
                           'proveedores_T2': p1, 'proveedores_legit': p0}
lim = collections.defaultdict(list)
for e in compras:
    rh = e['relacion_historica']
    if rh['limite_credito'] is not None:
        lim[e['comprador_id']].append((rh['limite_credito'], tipany(e), rh['utilizacion_credito']))
cambian = {b for b, s in lim.items() if len({round(x[0],2) for x in s})>1}
bust = {b for b, s in lim.items() if any(x[1]=='bust_out' for x in s)}
# un registro por cambio observado: (es_bust_out, factor, utilizacion en la compra previa)
cambios = []
for b in cambian:
    s = lim[b]
    for a, c in zip(s, s[1:]):
        if round(a[0],2) != round(c[0],2):
            cambios.append((b in bust, c[0]/a[0], a[2] if a[2] is not None else 0.0))
def _prec(f):
    sel = [x for x in cambios if f(x)]
    nb = sum(1 for x in sel if x[0])
    return {'n_cambios': len(sel), 'n_bust_out': nb, 'precision': round(nb/max(1,len(sel)),4)}
out['B4_T5'] = {'compradores_con_limite_observado': len(lim), 'compradores_con_cambio_limite': len(cambian),
                'compradores_bust_out': len(bust), 'cambio_y_bust_out': len(cambian & bust),
                'cambio_y_no_bust_out': len(cambian - bust),
                'precision_cambio_limite_para_bust_out': round(len(cambian & bust)/max(1,len(cambian)),4),
                # huellas de segundo nivel: el tipo de cambio, no solo su existencia
                'por_tipo_de_cambio': {
                    'cualquier_cambio': _prec(lambda x: True),
                    'aumento': _prec(lambda x: x[1] > 1),
                    'aumento_factor_1.5_a_2.5': _prec(lambda x: 1.5 <= x[1] <= 2.5),
                    'aumento_con_utilizacion_previa_lt_0.2': _prec(lambda x: x[1] > 1 and x[2] < 0.2),
                    'aumento_factor_exacto_2.0': _prec(lambda x: abs(x[1] - 2.0) < 1e-3),
                },
                'factores_bust_out': sorted(round(f,3) for x,f,_ in cambios if x),
                'n_cambios_legit': sum(1 for x in cambios if not x[0])}
json.dump(out, open(salida,'w',encoding='utf8'), indent=2, ensure_ascii=False)
print(json.dumps(out, indent=1))
