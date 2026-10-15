"""Pruebas en Python puro (sin Spark) de los jobs v3.  Uso:  python pruebas_jobs.py
Verifica: sintaxis de cada job, coherencia schema JSON del generador vs StructType, propiedades de
reglas_score (suma de contribuciones = score, decision, contexto), constantes compartidas.
NO ejecuta Spark: la ejecucion real en Databricks sigue pendiente."""
import ast, glob, itertools, json, os, random, re, sys
import numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import reglas_score as RS

ok = True
def chk(nombre, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + nombre + (f"  {extra}" if extra else ""))

# 1. sintaxis
for f in sorted(glob.glob(os.path.join(AQUI, "*.py"))):
    try:
        ast.parse(open(f, encoding="utf-8").read()); chk(f"sintaxis {os.path.basename(f)}", True)
    except SyntaxError as e:
        chk(f"sintaxis {os.path.basename(f)}", False, str(e))

# 2. reglas_score
rng = random.Random(1)
fac = list(RS.FACTORES)
malos = 0
for _ in range(2000):
    fl = {f: rng.random() < 0.5 for f in fac}
    c, fin = RS.descomponer(fl)
    if abs(sum(c.values()) - fin) > 1e-9 or abs(fin - RS.calcular_score(fl)) > 1e-9 or not 0 <= fin <= 1:
        malos += 1
chk("descomposicion aditiva exacta (2000 casos)", malos == 0)
# 5.1-E: sin factores activos calcular_score devolvia el ENTERO 0; mezclado con floats en un lote
# de CADS, la inferencia de tipos de Spark fallo (CANNOT_MERGE_TYPE) y el stream murio.
chk("calcular_score devuelve float (tambien sin factores activos)",
    all(type(RS.calcular_score(x)) is float for x in ({}, {f: False for f in fac}, {f: True for f in fac})))
chk("decidir monotono", RS.decidir(0.8, 0.7) == "bloquear" and RS.decidir(0.6, 0.7) == "revision_manual" and RS.decidir(0.2, 0.7) == "aprobar")
ctx = RS.construir_contexto({}, {}, 1234.5, 3, 0.4)
chk("contexto dim == DIM_CONTEXTO", len(ctx) == RS.DIM_CONTEXTO)
chk("contexto sin NULL con dicts vacios/None", len(RS.construir_contexto(None, None, 0.0, 0, 0.0)) == RS.DIM_CONTEXTO)
chk("calcular_factores con evento vacio", set(RS.calcular_factores({}, None, None)) == set(fac))
ev = {"event_type": "compra", "documento": {"tiene_oc_asociada": False}, "proveedor": {"antiguedad_dias": 5, "dias_desde_cambio_cuenta_destino": 3}}
fl = RS.calcular_factores(ev, {}, {})
chk("senales de evento disparan factores", fl["documento_anomalo"] and fl["cuenta_sospechosa"] and fl["proveedor_nuevo"])

# 3. constantes compartidas: nadie debe redefinirlas
for f in ("capa3_cads.py", "capa3b_aprendizaje_bandit.py", "capa5_shap_lite.py"):
    t = open(os.path.join(AQUI, f), encoding="utf-8").read()
    chk(f"{f} importa reglas_score", "import reglas_score as RS" in t)
    chk(f"{f} sin UMBRALES/DIM duplicados", not re.search(r"^(UMBRALES|DIM_CONTEXTO)\s*=\s*[\[\d]", t, re.M))

# 4. schema JSON del generador vs StructType -- estricto: nombres en ambas direcciones, tipos,
#    anidamiento y nulabilidad. Fase 5.7 (docs/roadmap_correccion.md, C8): antes buscaba
#    ReposDoc/generador/src/schema (ruta que no existe) detras de un `if os.path.isdir`, asi que
#    esta seccion se saltaba en silencio y la prueba igual imprimia TODO OK. Ahora, si no
#    encuentra los JSON Schema, FALLA. schema_eventos.py se lee con ast: no hace falta pyspark.
CANDIDATOS_SCHEMA = [
    os.path.join(AQUI, "..", "..", "src", "schema"),         # generador/ReposDoc/Jobs -> generador/src/schema
    os.path.join(AQUI, "..", "generador", "src", "schema"),  # layout anterior (Jobs junto a generador/)
]
js = next((os.path.normpath(c) for c in CANDIDATOS_SCHEMA if os.path.isdir(c)), None)
chk("JSON Schema del generador encontrados", js is not None,
    "buscado en: " + ", ".join(os.path.normpath(c) for c in CANDIDATOS_SCHEMA))


def leer_structtypes(ruta):
    """{variable: {campo: (tipo, struct_hijo_o_None, nullable)}} para cada `X = StructType([...])`
    de nivel superior. Un campo cuyo tipo es otra variable se resuelve contra las ya leidas (en
    schema_eventos.py los bloques se definen antes del evento que los usa)."""
    structs = {}
    for nodo in ast.parse(open(ruta, encoding="utf-8").read()).body:
        if not (isinstance(nodo, ast.Assign) and isinstance(nodo.value, ast.Call)
                and getattr(nodo.value.func, "id", "") == "StructType"):
            continue
        campos = {}
        for c in nodo.value.args[0].elts:
            nombre, t = c.args[0].value, c.args[1]
            nullable = c.args[2].value if len(c.args) > 2 else True
            if isinstance(t, ast.Name):
                campos[nombre] = ("struct", structs[t.id], nullable)
            else:
                campos[nombre] = (t.func.id, None, nullable)
        structs[nodo.targets[0].id] = campos
    return structs


TIPO_SPARK = {"string": "StringType", "number": "DoubleType", "integer": "IntegerType", "boolean": "BooleanType"}


def comparar_schema(js_obj, sp, ruta, problemas):
    props, req = js_obj.get("properties", {}), set(js_obj.get("required", []))
    for k in sorted(set(props) - set(sp)):
        problemas.append(f"{ruta}{k}: esta en el JSON Schema y falta en el StructType (from_json lo descarta)")
    for k in sorted(set(sp) - set(props)):
        problemas.append(f"{ruta}{k}: esta en el StructType y no en el JSON Schema (llegaria siempre NULL)")
    for k in sorted(set(props) & set(sp)):
        v = props[k]
        tipo_sp, hijo, nullable = sp[k]
        tipos = v["type"] if isinstance(v["type"], list) else [v["type"]]
        base = [t for t in tipos if t != "null"][0]
        if base == "object":
            esperado = "struct"
        elif base == "string" and v.get("format") == "date-time":
            esperado = "TimestampType"
        else:
            esperado = TIPO_SPARK.get(base, "?" + base)
        if tipo_sp != esperado:
            problemas.append(f"{ruta}{k}: JSON {tipos}{' (date-time)' if v.get('format') == 'date-time' else ''} "
                             f"exige {esperado}, el StructType tiene {tipo_sp}")
        if not nullable and ("null" in tipos or k not in req):
            problemas.append(f"{ruta}{k}: nullable=False en el StructType pero el JSON Schema admite null o ausencia")
        if base == "object" and hijo is not None:
            comparar_schema(v, hijo, ruta + k + ".", problemas)


if js is not None:
    structs = leer_structtypes(os.path.join(AQUI, "schema_eventos.py"))
    for nom, var in (("features_event_schema.json", "EVENTO_FEATURES_SCHEMA"),
                     ("ground_truth_schema.json", "GROUND_TRUTH_SCHEMA")):
        problemas = []
        comparar_schema(json.load(open(os.path.join(js, nom), encoding="utf-8")), structs[var], "", problemas)
        chk(f"{nom} == {var} (nombres, tipos, anidamiento, nulabilidad)", not problemas,
            "".join("\n      " + p for p in problemas))
    # SCHEMA_VERSION se repite en src/config.py y schema_eventos.py (CLAUDE.md #3). Se compara por
    # texto para no importar config.py (carga .env).
    patron = r"""^SCHEMA_VERSION\s*=\s*["']([^"']+)["']"""
    v_gen = re.search(patron, open(os.path.join(js, "..", "config.py"), encoding="utf-8").read(), re.M)
    v_job = re.search(patron, open(os.path.join(AQUI, "schema_eventos.py"), encoding="utf-8").read(), re.M)
    chk("SCHEMA_VERSION igual en src/config.py y schema_eventos.py",
        bool(v_gen and v_job and v_gen.group(1) == v_job.group(1)),
        f"generador={v_gen and v_gen.group(1)} jobs={v_job and v_job.group(1)}")
# 5. Aislamiento test/tesis (Fase 5, opcion A): ningun capa*.py arma a mano un nombre de recurso
#    con estado. Todos deben salir de entorno.py (prefijo PIPELINE_ENTORNO); uno solo escrito a
#    mano escribiria fuera del prefijo de su entorno y mezclaria la prueba con la tesis. Se miran
#    solo literales de CODIGO (ast), no docstrings ni comentarios, donde estas rutas aparecen
#    como documentacion.
PROHIBIDOS_LITERAL = [
    (r"^/mnt/", "ruta montada (usar ENV.delta / ENV.checkpoint)"),
    (r"^(abfss|wasbs)://", "ruta de Storage (usar ENV.delta / ENV.checkpoint)"),
    (r"^/Workspace/", "carpeta de codigo (usar PIPELINE_SRC)"),
    (r"^(features|pendiente):", "clave de Redis (usar ENV.clave_redis)"),
    (r"\w\.(pkl|model)$", "nombre de blob (usar ENV.blob)"),   # \w: un sufijo suelto (tempfile) no cuenta
    (r"^snapshots$", "contenedor de blobs (usar ENV.BLOB_CONTAINER)"),
]


def _docstrings(arbol):
    ids = set()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if nodo.body and isinstance(nodo.body[0], ast.Expr) and isinstance(getattr(nodo.body[0], "value", None), ast.Constant):
                ids.add(id(nodo.body[0].value))
    return ids


def _args_de_env(arbol):
    """Literales pasados DIRECTAMENTE a una funcion de entorno.py (ENV.blob("x.pkl")): son el
    nombre base que entorno.py prefija, no un nombre armado a mano."""
    ids = set()
    for nodo in ast.walk(arbol):
        if (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Attribute)
                and isinstance(nodo.func.value, ast.Name) and nodo.func.value.id == "ENV"):
            ids.update(id(a) for a in nodo.args)
    return ids


def literales_prohibidos(ruta):
    arbol = ast.parse(open(ruta, encoding="utf-8").read())
    excluidos = _docstrings(arbol) | _args_de_env(arbol)
    hallados = []
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Constant) and isinstance(nodo.value, str) and id(nodo) not in excluidos:
            for patron, motivo in PROHIBIDOS_LITERAL:
                if re.search(patron, nodo.value):
                    hallados.append(f"linea {nodo.lineno}: {nodo.value!r} -> {motivo}")
    return hallados


for f in sorted(glob.glob(os.path.join(AQUI, "capa*.py"))):
    malos = literales_prohibidos(f)
    chk(f"{os.path.basename(f)} sin nombres de recurso escritos a mano", not malos,
        "".join("\n      " + m for m in malos))
    t = open(f, encoding="utf-8").read()
    chk(f"{os.path.basename(f)} importa entorno", "import entorno as ENV" in t)

# createDataFrame con schema explicito (StructType), nunca inferido ni con una lista de nombres:
# la inferencia depende del contenido de cada lote (5.1-E: un score 0 entero entre floats tumbo CADS).
def _create_df_sin_schema(ruta):
    arbol = ast.parse(open(ruta, encoding="utf-8").read())
    # Nombres asignados a StructType(...) en cualquier parte del archivo
    structs = {
        obj.id for nodo in ast.walk(arbol) if isinstance(nodo, ast.Assign)
        and isinstance(nodo.value, ast.Call) and getattr(nodo.value.func, "id", None) == "StructType"
        for obj in nodo.targets if isinstance(obj, ast.Name)
    }
    malos = []
    for nodo in ast.walk(arbol):
        if (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Attribute)
                and nodo.func.attr == "createDataFrame"):
            schema = nodo.args[1] if len(nodo.args) > 1 else next(
                (k.value for k in nodo.keywords if k.arg == "schema"), None)
            es_struct = (isinstance(schema, ast.Call) and getattr(schema.func, "id", None) == "StructType")                 or (isinstance(schema, ast.Name) and schema.id in structs)
            if not es_struct:
                malos.append(f"linea {nodo.lineno}")
    return malos


for f in sorted(glob.glob(os.path.join(AQUI, "capa*.py"))):
    malos = _create_df_sin_schema(f)
    chk(f"{os.path.basename(f)}: createDataFrame con schema explicito", not malos, ", ".join(malos))

# entorno.py: falla sin PIPELINE_ENTORNO y separa de verdad los dos entornos
import importlib, subprocess
def _entorno_con(valor, cuenta="cuentaprueba"):
    env = {k: v for k, v in os.environ.items() if k not in ("PIPELINE_ENTORNO", "STORAGE_ACCOUNT")}
    if valor is not None:
        env["PIPELINE_ENTORNO"] = valor
    if cuenta is not None:
        env["STORAGE_ACCOUNT"] = cuenta
    codigo = ("import sys; sys.path.insert(0, %r); import entorno as E; "
              "print(E.delta('t'), E.checkpoint('j'), E.clave_redis('features','2a','c','p'), E.blob('b.pkl'))" % AQUI)
    return subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, env=env)
r_sin, r_mal = _entorno_con(None), _entorno_con("produccion")
chk("entorno.py falla sin PIPELINE_ENTORNO", r_sin.returncode != 0 and "PIPELINE_ENTORNO" in r_sin.stderr)
chk("entorno.py falla con un entorno invalido", r_mal.returncode != 0)
r_sin_cuenta = _entorno_con("test", cuenta=None)
chk("entorno.py falla sin STORAGE_ACCOUNT",
    r_sin_cuenta.returncode != 0 and "STORAGE_ACCOUNT" in r_sin_cuenta.stderr)
r_test, r_tesis = _entorno_con("test"), _entorno_con("tesis")
n_test, n_tesis = r_test.stdout.split(), r_tesis.stdout.split()
chk("entorno.py: test y tesis no comparten ningun nombre",
    r_test.returncode == 0 and r_tesis.returncode == 0 and len(n_test) == 4 and not set(n_test) & set(n_tesis),
    f"test={n_test} tesis={n_tesis}")
chk("entorno.py: cada nombre de test lleva el prefijo test",
    all("test" in x.split("/")[:4] or x.startswith("test") for x in n_test), str(n_test))

# 6. RELOJ_ESCALA (CLAUDE.md §3): debe ser igual en el generador y en CAL. El setup la inyecta en
#    el cluster y CAL no debe tener un default propio (con default, una diferencia con el .env del
#    generador pasaria en silencio).
cal_txt = open(os.path.join(AQUI, "capa1_cal.py"), encoding="utf-8").read()
setup_txt = open(os.path.join(AQUI, "setup_databricks_job.sh"), encoding="utf-8").read()
chk("capa1_cal.py sin default silencioso para RELOJ_ESCALA",
    not re.search(r'environ\.get\(\s*["\']RELOJ_ESCALA["\']\s*,', cal_txt) and "_leer_escala_reloj" in cal_txt)
chk("setup_databricks_job.sh inyecta RELOJ_ESCALA en el cluster",
    re.search(r'"RELOJ_ESCALA":\s*"\$RELOJ_ESCALA"', setup_txt) is not None)

# 7. Acceso a Storage sin mount (5.1-D): entorno.py arma rutas abfss:// con STORAGE_ACCOUNT, asi que
#    el setup debe inyectar esa variable y la clave de la cuenta (como referencia a secret, nunca
#    en claro) para el endpoint dfs. Sin la clave, los jobs fallan al primer acceso a Delta.
chk("setup_databricks_job.sh inyecta STORAGE_ACCOUNT en el cluster",
    re.search(r'"STORAGE_ACCOUNT":\s*"\$STORAGE_ACCOUNT"', setup_txt) is not None)
chk("setup_databricks_job.sh pone la clave abfss como referencia a secret",
    re.search(r'"spark\.hadoop\.fs\.azure\.account\.key\.\$STORAGE_ACCOUNT\.dfs\.core\.windows\.net":\s*'
              r'"\{\{secrets/\$SECRET_SCOPE/blob-storage-account-key\}\}"', setup_txt) is not None)

# 8. Sinks idempotentes por event_id (5.4, C4): CADS y 3b escriben con MERGE (delta_util.py), nunca
#    con append puro -- un lote reintentado duplicaba filas. Y 3b borra los pendiente:cads de Redis
#    solo DESPUES de escribir Delta y guardar el bandit (si borraba antes y el lote se reintentaba,
#    los eventos volvian como huerfanos falsos).
du_txt = open(os.path.join(AQUI, "delta_util.py"), encoding="utf-8").read()
chk("delta_util.py: dedup en el lote + MERGE solo-insercion",
    "dropDuplicates" in du_txt and "whenNotMatchedInsertAll" in du_txt and "whenMatched" not in du_txt)
for f in ("capa3_cads.py", "capa3b_aprendizaje_bandit.py"):
    t = open(os.path.join(AQUI, f), encoding="utf-8").read()
    chk(f"{f}: sink Delta con insertar_sin_duplicados, sin append",
        "insertar_sin_duplicados(" in t and not re.search(r'format\("delta"\)\.mode\("append"\)', t))


def _orden_3b(ruta):
    """Lineas de insertar_sin_duplicados, _guardar_estado_bandit y r.delete dentro de
    procesar_batch_aprendizaje, y si algun delete quedo dentro de un bucle."""
    arbol = ast.parse(open(ruta, encoding="utf-8").read())
    fn = next(n for n in ast.walk(arbol)
              if isinstance(n, ast.FunctionDef) and n.name == "procesar_batch_aprendizaje")
    lineas = {"insertar": [], "guardar": [], "delete": []}
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            nombre = getattr(n.func, "id", None) or getattr(n.func, "attr", None)
            clave = {"insertar_sin_duplicados": "insertar", "_guardar_estado_bandit": "guardar",
                     "delete": "delete"}.get(nombre)
            if clave:
                lineas[clave].append(n.lineno)
    en_bucle = any(isinstance(c, ast.Call) and getattr(c.func, "attr", None) == "delete"
                   for b in ast.walk(fn) if isinstance(b, (ast.For, ast.While)) for c in ast.walk(b))
    return lineas, en_bucle


l3b, delete_en_bucle = _orden_3b(os.path.join(AQUI, "capa3b_aprendizaje_bandit.py"))
chk("capa3b: pendiente:cads se borra despues de Delta y del bandit, fuera del bucle",
    l3b["insertar"] and l3b["guardar"] and l3b["delete"] and not delete_en_bucle
    and min(l3b["delete"]) > max(l3b["insertar"] + l3b["guardar"]), str(l3b))

# 9. Contexto as-of (5.2, C2) y agregados deterministas en CAL (5.3, C3).
#    CADS solo puede usar contexto 2a/2b ESTRICTAMENTE anterior al evento: medido en 5.1/5.4, el
#    desfase real entre streams es de dias simulados y podia meter informacion del futuro.
T = RS.CLAVE_TS_CONTEXTO
H = 3600.0
VIEJO = RS.EDAD_MAX_CONTEXTO_H_SIM * H
f_ok, d_ok, x_ok, m_ok = RS.contexto_as_of({"a": 1, T: 100.0}, 200.0)
chk("as-of: contexto anterior se usa (desfase negativo)",
    f_ok == {"a": 1, T: 100.0} and d_ok == -100.0 and not x_ok and m_ok is None)
chk("as-of: contexto del futuro se descarta",
    RS.contexto_as_of({"a": 1, T: 300.0}, 200.0) == ({}, 100.0, True, RS.MOTIVO_FUTURO_O_PROPIO))
chk("as-of: contexto que incluye el propio evento (mismo ts) se descarta",
    RS.contexto_as_of({"a": 1, T: 200.0}, 200.0) == ({}, 0.0, True, RS.MOTIVO_FUTURO_O_PROPIO))
chk("as-of: valor sin marca de tiempo (formato anterior) se descarta",
    RS.contexto_as_of({"a": 1}, 200.0) == ({}, None, True, RS.MOTIVO_SIN_MARCA)
    and RS.contexto_as_of({"a": 1, T: None}, 200.0)[3] == RS.MOTIVO_SIN_MARCA)
chk("as-of: evento sin timestamp descarta el contexto", RS.contexto_as_of({"a": 1, T: 1.0}, None)[2])
chk("as-of: sin valor en Redis no es un descarte",
    RS.contexto_as_of({}, 200.0) == ({}, None, False, None) and RS.contexto_as_of(None, 200.0) == ({}, None, False, None))
# 5.6: edad maxima en tiempo simulado (limite inclusivo: exactamente la edad maxima todavia se usa)
t_ev = 10_000_000.0
chk("edad maxima: contexto de exactamente EDAD_MAX se usa",
    RS.contexto_as_of({"a": 1, T: t_ev - VIEJO}, t_ev)[2] is False)
chk("edad maxima: contexto 1 s mas viejo se descarta por 'viejo'",
    RS.contexto_as_of({"a": 1, T: t_ev - VIEJO - 1}, t_ev) == ({}, -(VIEJO + 1), True, RS.MOTIVO_VIEJO))
chk("edad maxima = ventana mas larga de CAL (cal_ventanas.VENTANA_HORAS_SIM)",
    RS.EDAD_MAX_CONTEXTO_H_SIM == max(ast.literal_eval(next(
        n.value for n in ast.parse(open(os.path.join(AQUI, "cal_ventanas.py"), encoding="utf-8").read()).body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "VENTANA_HORAS_SIM")).values()))


def _llamadas(arbol, nombre):
    return [n for n in ast.walk(arbol) if isinstance(n, ast.Call)
            and (getattr(n.func, "id", None) == nombre or getattr(n.func, "attr", None) == nombre)]


cal_arbol = ast.parse(cal_txt)
cv_txt = open(os.path.join(AQUI, "cal_ventanas.py"), encoding="utf-8").read()
cv_arbol = ast.parse(cv_txt)
chk("CAL: sin first() (no determinista, 5.3)", not _llamadas(cal_arbol, "first") and not _llamadas(cv_arbol, "first"))
chk("CAL: relacion_historica/categoria/event_id con max_by", len(_llamadas(cv_arbol, "max_by")) >= 3)
chk("capa1_cal: checkpoint cal-v5 (5.10 cambio el plan de streaming)",
    any(isinstance(a, ast.Constant) and a.value == "cal-v5" for c in _llamadas(cal_arbol, "checkpoint") for a in c.args))
# 5.10: una sola lectura del hub -- sin window() por rama ni union de ramas (cada rama leia el hub)
chk("capa1_cal: una sola rama (sin window() ni unionByName; 5.10)",
    not _llamadas(cal_arbol, "window") and not _llamadas(cal_arbol, "unionByName")
    and not _llamadas(cal_arbol, "union") and len(_llamadas(cal_arbol, "readStream")) <= 1
    and cal_txt.count(".readStream") == 1)
chk("capa1_cal: ventana por fila (cal_ventanas) y watermark sobre ventana_fin con margen",
    len(_llamadas(cal_arbol, "asignar_ventana")) == 1 and len(_llamadas(cal_arbol, "agregar_contexto")) == 1
    and any(isinstance(c.args[0], ast.Constant) and c.args[0].value == "ventana_fin"
            and getattr(c.args[1].func, "id", None) == "margen_watermark" for c in _llamadas(cal_arbol, "withWatermark"))
    and len(_llamadas(cal_arbol, "withWatermark")) == 1)
_fn_ventana = next(n for n in ast.walk(cv_arbol) if isinstance(n, ast.FunctionDef) and n.name == "asignar_ventana")
chk("cal_ventanas: ventanas en horas simuladas (asignar_ventana no usa RELOJ_ESCALA, 5.2)",
    "VENTANA_HORAS_SIM" in ast.unparse(_fn_ventana)
    and not any("escala" in (getattr(n, "id", None) or getattr(n, "arg", None) or "").lower()
                for n in ast.walk(_fn_ventana)))
chk("CAL: publica ts_max_ventana", '.alias("ts_max_ventana")' in cv_txt and 'col("ts_max_ventana")' in cal_txt)
chk("CONTEXTO_CAL_SCHEMA incluye ts_max_ventana (TimestampType, nullable)",
    leer_structtypes(os.path.join(AQUI, "schema_eventos.py"))["CONTEXTO_CAL_SCHEMA"].get("ts_max_ventana")
    == ("TimestampType", None, True))
for f in ("capa2a_features_tabulares.py", "capa2b_gesf.py"):
    t = open(os.path.join(AQUI, f), encoding="utf-8").read()
    chk(f"{f}: guarda RS.CLAVE_TS_CONTEXTO en Redis",
        "RS.CLAVE_TS_CONTEXTO:" in t and 'col("' + ("" if "2a" in f else "c.") + 'ts_max_ventana").cast("double")' in t)
cads_txt = open(os.path.join(AQUI, "capa3_cads.py"), encoding="utf-8").read()
# 5.11: 2a y 2b pasan por RS.elegir_contexto (que aplica contexto_as_of a cada version guardada)
chk("capa3_cads: 2a y 2b pasan por RS.elegir_contexto (guardia as-of por version) antes de usarse",
    cads_txt.count("RS.elegir_contexto(") == 2 and "RS.contexto_as_of(" not in cads_txt
    and not re.search(r"features_2[ab]\s*=\s*json\.loads", cads_txt))
_aridad = RS.elegir_contexto({}, 0.0)
_cads_arbol = ast.parse(cads_txt)
_asigs = [n for n in ast.walk(_cads_arbol) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
          and getattr(n.value.func, "attr", None) == "elegir_contexto"]
chk("capa3_cads: desempaqueta elegir_contexto con la aridad actual (si no, falla recien en Databricks)",
    len(_asigs) == 2 and all(isinstance(a.targets[0], ast.Tuple) and len(a.targets[0].elts) == len(_aridad)
                             for a in _asigs), f"aridad {len(_aridad)}")
chk("capa3_cads: Delta guarda enqueued_time, el desfase/descarte y la version de cada contexto",
    all(f'"{c}"' in cads_txt for c in ("enqueued_time", "desfase_ctx_2a_seg_sim", "ctx_2a_descartado",
                                         "desfase_ctx_2b_seg_sim", "ctx_2b_descartado",
                                         "ctx_2a_motivo", "ctx_2b_motivo", "ctx_2a_version", "ctx_2b_version")))
# la fila Delta se arma por posicion: si la tupla y el schema no tienen el mismo largo, falla recien
# en Databricks (createDataFrame). *FACTORES aparece una vez en cada lado.
_tupla_delta = next(n for n in ast.walk(_cads_arbol) if isinstance(n, ast.Call)
                    and getattr(n.func, "attr", None) == "append" and getattr(n.func.value, "id", "") == "filas_delta")
_n_schema = next(n for n in ast.walk(_cads_arbol) if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "SCHEMA_DELTA_DECISIONES")
_n_tupla, _n_campos = len(_tupla_delta.args[0].elts), len(_n_schema.value.args[0].elts)
chk("capa3_cads: la fila Delta tiene tantos elementos como SCHEMA_DELTA_DECISIONES",
    _n_tupla == _n_campos, f"fila {_n_tupla} vs schema {_n_campos}")

# 5.11: version actual + previa del contexto en Redis (RS.combinar_versiones / elegir_contexto)
def A_(ts, **k):
    return {"a": 1, T: ts, **k}


L = RS.CLAVE_VERSIONES
chk("versiones: actual valida se usa (version 'actual')",
    RS.elegir_contexto({L: [A_(150.0), A_(100.0)]}, 200.0) == (A_(150.0), -50.0, False, None, RS.VERSION_ACTUAL))
chk("versiones: actual propia o futura y previa valida -> se usa la previa",
    RS.elegir_contexto({L: [A_(200.0), A_(100.0)]}, 200.0) == (A_(100.0), -100.0, False, None, RS.VERSION_PREVIA)
    and RS.elegir_contexto({L: [A_(900.0), A_(100.0)]}, 200.0)[4] == RS.VERSION_PREVIA)
chk("versiones: ambas del futuro -> descarte con desfase y motivo de la ACTUAL, sin version",
    RS.elegir_contexto({L: [A_(900.0), A_(300.0)]}, 200.0) == ({}, 700.0, True, RS.MOTIVO_FUTURO_O_PROPIO, None))
chk("versiones: actual futura y previa mas vieja que la edad maxima -> descarte (la previa no salta la guardia)",
    RS.elegir_contexto({L: [A_(t_ev + 1), A_(t_ev - VIEJO - 1)]}, t_ev)
    == ({}, 1.0, True, RS.MOTIVO_FUTURO_O_PROPIO, None))
chk("versiones: formato anterior (una sola version, sin lista) se sigue leyendo",
    RS.elegir_contexto(A_(100.0), 200.0) == (A_(100.0), -100.0, False, None, RS.VERSION_ACTUAL)
    and RS.elegir_contexto(A_(300.0), 200.0)[2:] == (True, RS.MOTIVO_FUTURO_O_PROPIO, None))
chk("versiones: sin valor en Redis no es descarte",
    RS.elegir_contexto({}, 200.0) == ({}, None, False, None, None)
    and RS.elegir_contexto(None, 200.0) == ({}, None, False, None, None))
_c = RS.combinar_versiones({L: [A_(100.0), A_(50.0)]}, [A_(300.0, b=2), A_(200.0), A_(300.0, b=1)])
chk("combinar: quedan las 2 mas recientes, una por ts_contexto, la mas reciente primero",
    [v[T] for v in _c[L]] == [300.0, 200.0], str(_c))
_lote = [A_(300.0, b=2), A_(200.0), A_(300.0, b=1), A_(120.0)]
_res = {json.dumps(RS.combinar_versiones(A_(100.0), list(p)), sort_keys=True) for p in itertools.permutations(_lote)}
chk("combinar: el resultado no depende del orden de las filas del lote (empate de ts incluido)", len(_res) == 1)
_una = RS.combinar_versiones(None, _lote)
chk("combinar: re-aplicar el mismo lote (reintento de foreachBatch) deja el mismo valor",
    RS.combinar_versiones(_una, _lote) == _una)
chk("combinar: lee el formato anterior como version guardada",
    [v[T] for v in RS.combinar_versiones(A_(100.0), [A_(200.0)])[L]] == [200.0, 100.0])
chk("combinar: versiones sin marca de tiempo quedan detras de las que tienen",
    [v.get(T) for v in RS.combinar_versiones(None, [{"a": 1}, A_(5.0)])[L]] == [5.0, None])
# Prueba NEGATIVA: el caso que motiva 5.11. Con solo la ultima version (lo de antes) el evento t=200
# queda sin contexto aunque existia uno anterior valido; con la previa guardada, lo recupera.
_dos = RS.combinar_versiones(RS.combinar_versiones(None, [A_(100.0)]), [A_(200.0)])
chk("negativa: solo la ultima version (comportamiento anterior) deja al evento sin contexto; la previa lo recupera",
    RS.contexto_as_of(_dos[L][0], 200.0)[2] is True and RS.elegir_contexto(_dos, 200.0)[4] == RS.VERSION_PREVIA)


class _RedisFalso:
    """Cliente minimo: cuenta idas a Redis (MGET = 1, pipeline.execute = 1)."""
    def __init__(self):
        self.datos, self.idas, self.ttl = {}, 0, {}

    def mget(self, claves):
        self.idas += 1
        return [self.datos.get(c) for c in claves]

    def pipeline(self):
        padre, cola = self, []

        class _P:
            def set(self, c, v, ex=None):
                cola.append((c, v, ex))

            def execute(self):
                padre.idas += 1
                for c, v, ex in cola:
                    padre.datos[c], padre.ttl[c] = v, ex
        return _P()


_r = _RedisFalso()
RS.escribir_versiones(_r, {"k1": [A_(100.0)], "k2": [A_(10.0), A_(20.0)]}, 86400)
RS.escribir_versiones(_r, {"k1": [A_(200.0)]}, 86400)
RS.escribir_versiones(_r, {}, 86400)
chk("escribir_versiones: 2 idas a Redis por lote (MGET + pipeline), 0 con lote vacio", _r.idas == 4, f"idas {_r.idas}")
chk("escribir_versiones: la actual pasa a previa y se conserva el TTL de higiene",
    [v[T] for v in json.loads(_r.datos["k1"])[L]] == [200.0, 100.0]
    and [v[T] for v in json.loads(_r.datos["k2"])[L]] == [20.0, 10.0] and set(_r.ttl.values()) == {86400})
for f in ("capa2a_features_tabulares.py", "capa2b_gesf.py"):
    t = open(os.path.join(AQUI, f), encoding="utf-8").read()
    chk(f"{f}: escribe con RS.escribir_versiones (sin SET directo de la clave features, 5.11)",
        t.count("RS.escribir_versiones(") == 1 and "pipe.set(" not in t)

from metricas_stream import COLUMNAS as COL_MET, filas_de_progreso
_prog = [
    {"batchId": 0, "timestamp": "t0", "numInputRows": 5, "durationMs": {"triggerExecution": 900},
     "eventTime": {"watermark": "w0"}, "stateOperators": [{"numRowsDroppedByWatermark": 0}]},
    {"batchId": 1, "timestamp": "t1", "numInputRows": 0, "stateOperators": []},          # en reposo
    {"batchId": 1, "timestamp": "t2", "numInputRows": 3, "durationMs": {"triggerExecution": 400},
     "stateOperators": [{"numRowsDroppedByWatermark": 2}, {"numRowsDroppedByWatermark": 1}]},
    {"batchId": 0, "timestamp": "t0", "numInputRows": 5},                                 # repetido
]
_f = filas_de_progreso(_prog, set())
chk("metricas_stream: un registro por lote real, sin reposo ni repetidos, suma descartes de todos los operadores",
    [(f[0], f[2], f[3]) for f in _f] == [(0, 5, 0), (1, 3, 3)] and all(len(f) == len(COL_MET) for f in _f), str(_f))
chk("metricas_stream: no repite lotes ya registrados", filas_de_progreso(_prog, {0, 1}) == [])

# 10. Grafo de 2b sin peso en las aristas (5.9): el "acumulado" se inflaba con cada reemision de
#     ventana de CAL (modo update) y nadie lo leia. Snapshots v3 para no mezclar con el grafo viejo.
gesf_txt = open(os.path.join(AQUI, "capa2b_gesf.py"), encoding="utf-8").read()
gesf_arbol = ast.parse(gesf_txt)
chk("capa2b: aristas sin peso (sin 'weight' en el codigo)",
    not any(isinstance(n, ast.Constant) and n.value == "weight" for n in ast.walk(gesf_arbol))
    and not any(k.arg == "weight" for c in _llamadas(gesf_arbol, "add_edge") for k in c.keywords))
chk("capa2b: snapshots versionados v3 (grafo y modelo de la misma version)",
    'ENV.blob("gesf_grafo_v3.pkl")' in gesf_txt and 'ENV.blob("gesf_w2v_v3.model")' in gesf_txt)

# 11. Modelo de riesgo en CADS (4.1b): el modelo v3 evaluado SIN scikit-learn (modelo_riesgo.py).
import hashlib
import modelo_riesgo as MR
DIR_MODELOS = os.path.normpath(os.path.join(AQUI, "..", "..", "docs", "modelo_fase4"))
_ruta_modelo = os.path.join(DIR_MODELOS, RS.MODELO_BLOB_NAME)
chk("modelo: el export portable versionado existe", os.path.isfile(_ruta_modelo), _ruta_modelo)
_datos_modelo = open(_ruta_modelo, "rb").read() if os.path.isfile(_ruta_modelo) else b""
chk("modelo: huella del archivo = reglas_score.MODELO_SHA256 (lo que CADS y el setup exigen)",
    hashlib.sha256(_datos_modelo).hexdigest() == RS.MODELO_SHA256)
_M = MR.cargar(_datos_modelo, RS.MODELO_SHA256)
try:
    MR.cargar(_datos_modelo, "0" * 64)
    _rechaza = False
except RuntimeError:
    _rechaza = True
chk("modelo: cargar() rechaza una huella distinta (CADS no arranca con otro modelo)", _rechaza)
chk("modelo: version del export = RS.MODELO_VERSION y nombre de archivo coherente",
    _M["version"] == RS.MODELO_VERSION and RS.MODELO_VERSION in RS.MODELO_BLOB_NAME)
_fx = json.load(open(os.path.join(DIR_MODELOS, f"paridad_{RS.MODELO_VERSION}_portable.json"), encoding="utf-8"))
_Xfx = np.array([[np.nan if v is None else v for v in fila] for fila in _fx["filas"]], dtype=float)
_dif = float(np.max(np.abs(MR.puntuar_matriz(_Xfx, _M) - np.array(_fx["p_sklearn"]))))
chk("modelo: paridad con predict_proba del .joblib (400 filas con nulos, categorias no vistas, extremos)",
    _dif <= 1e-12 and np.isnan(_Xfx).any(), f"max dif {_dif:.1e}")
sys.path.insert(0, js)
from event_split import CAMPOS_PROHIBIDOS_EN_FEATURES  # noqa: E402
chk("modelo: ninguna columna es un campo de etiqueta (frontera anti-fuga)",
    not any(set(c.split(".")) & CAMPOS_PROHIBIDOS_EN_FEATURES for c in _M["columnas"]))
_props = json.load(open(os.path.join(js, "features_event_schema.json"), encoding="utf-8"))["properties"]


def _en_schema(ruta):
    nodo = {"properties": _props}
    for parte in ruta.split("."):
        nodo = (nodo.get("properties") or {}).get(parte)
        if nodo is None:
            return False
    return True


chk("modelo: todas sus columnas existen en features_event_schema.json (solo campos del evento)",
    all(_en_schema(c) for c in _M["columnas"]), str([c for c in _M["columnas"] if not _en_schema(c)]))
_ev_prueba = {"event_type": "compra", "monto": 1500.0, "documento": {"tiene_oc_asociada": True},
              "dispositivo": {"red_conexion": "vpn"}, "geo": {"pais_comprador": "ZZ"}}
chk("modelo: puntuar(dict anidado) = puntuar_matriz(matriz) y da probabilidades en (0, 1)",
    np.array_equal(MR.puntuar([_ev_prueba], _M), MR.puntuar_matriz(MR.matriz([_ev_prueba], _M), _M))
    and 0 < float(MR.puntuar([_ev_prueba], _M)[0]) < 1 and len(MR.puntuar([], _M)) == 0)
_mr_txt = open(os.path.join(AQUI, "modelo_riesgo.py"), encoding="utf-8").read()
chk("modelo_riesgo.py: sin scikit-learn, joblib ni pickle (el cluster no los necesita)",
    not re.search(r"^\s*(import|from)\s+(sklearn|joblib|pickle)\b", _mr_txt, re.M))
_cads_arbol = ast.parse(cads_txt)
_puntuar = _llamadas(_cads_arbol, "puntuar_matriz") + _llamadas(_cads_arbol, "matriz")
_bucles = [n for n in ast.walk(_cads_arbol) if isinstance(n, (ast.For, ast.While))]
chk("capa3_cads: el modelo arma y puntua el lote UNA vez, fuera del bucle por evento",
    len(_puntuar) == 2 and not _llamadas(_cads_arbol, "puntuar")
    and not any(c in ast.walk(b) for b in _bucles for c in _puntuar))
chk("capa3_cads: carga el modelo con la huella de reglas_score y sin pickle",
    "MR.cargar(datos, RS.MODELO_SHA256)" in cads_txt and "ENV.blob(RS.MODELO_BLOB_NAME)" in cads_txt)
chk("capa3_cads: score de la decision = modelo; la heuristica se guarda aparte",
    "score = float(scores_modelo[k])" in cads_txt and "score_heuristica = RS.calcular_score(factores)" in cads_txt
    and '"score_heuristica"' in cads_txt and '"modelo_version"' in cads_txt)
# 4.1b, decision B: bandit sin informacion -> brazo del medio (antes argmax -> brazo 0 siempre)
chk("bandit: empate exacto -> brazo del medio; sin empate, el mayor",
    RS.elegir_brazo([1.0, 1.0, 1.0]) == 1 and RS.elegir_brazo([2.0, 1.0, 1.0]) == 0
    and RS.elegir_brazo([1.0, 1.0, 2.0]) == 2 and RS.elegir_brazo([1.0, 2.0, 2.0]) == 1
    and RS.elegir_brazo([2.0, 1.0, 2.0]) == 0 and RS.UMBRALES[RS.BRAZO_SIN_INFORMACION] == 0.5)
chk("capa3_cads: elige brazo con RS.elegir_brazo (sin np.argmax propio)",
    "RS.elegir_brazo(" in cads_txt and "argmax" not in cads_txt)
chk("bandit y DTRO versionados (v3): el score cambio de significado",
    RS.BLOB_BANDIT_NAME == "cads_bandit_v3.pkl"
    and 'ENV.blob("dtro_baseline_v3.pkl")' in open(os.path.join(AQUI, "capa4_dtro.py"), encoding="utf-8").read())
# 4.1c: SHAP del modelo (TreeSHAP propio) contra Shapley EXACTO por enumeracion (referencia generada
# en local por src/validacion/validar_treeshap.py, que enumera los 2^k subconjuntos de cada arbol)
_ref = json.load(open(os.path.join(DIR_MODELOS, f"shap_{RS.MODELO_VERSION}_referencia.json"), encoding="utf-8"))
_Xr = np.array([[np.nan if v is None else v for v in f] for f in _ref["filas"]], dtype=float)
_phi = MR.explicar_matriz(_Xr, _M)
chk("SHAP: TreeSHAP = Shapley exacto (filas de mayor score, al azar y de estres)",
    _ref["modelo_sha256"] == RS.MODELO_SHA256
    and float(np.max(np.abs(_phi - np.array(_ref["phi_exacto"])))) <= 1e-9 and np.isnan(_Xr).any(),
    f"max dif {float(np.max(np.abs(_phi - np.array(_ref['phi_exacto'])))):.1e}")
_pr = MR.puntuar_matriz(_Xr, _M)
chk("SHAP: eficiencia valor_base + sum(phi) = logit(probabilidad del modelo)",
    float(np.max(np.abs(MR.valor_base(_M) + _phi.sum(axis=1) - np.log(_pr / (1 - _pr))))) <= 1e-9)
chk("SHAP: una feature que no cambia el recorrido de ningun arbol recibe phi 0 (columnas sin uso)",
    all(abs(_phi[:, j]).max() == 0 for j in range(len(_M["columnas"]))
        if j not in {(list(_M["orden_cat"]) + list(_M["orden_num"]))[int(a["feature_idx"][i])]
                     for a in _M["arboles"] for i in range(len(a["value"])) if not a["is_leaf"][i]}))
_c5 = open(os.path.join(AQUI, "capa5_shap_lite.py"), encoding="utf-8").read()
chk("capa5: SHAP del modelo con MR.explicar_matriz sobre x_modelo, mismo modelo y huella que CADS",
    "MR.explicar_matriz(" in _c5 and 'f["x_modelo"]' in _c5 and "RS.MODELO_SHA256" in _c5
    and "ENV.blob(RS.MODELO_BLOB_NAME)" in _c5 and not re.search(r"^\s*(import|from)\s+(shap|sklearn|joblib)", _c5, re.M))
chk("capa5: la heuristica se verifica contra score_heuristica (no contra score_riesgo, que es el modelo)",
    "abs(score_recalculado - score_h)" in _c5 and "score_recalculado - fila[\"score_riesgo\"]" not in _c5)
chk("capa3_cads: guarda x_modelo (entrada exacta del modelo) para SHAP-lite",
    '"x_modelo"' in cads_txt and "for v in X_modelo[k]" in cads_txt)
_setup = open(os.path.join(AQUI, "setup_databricks_job.sh"), encoding="utf-8").read()
chk("setup: sube el modelo tras verificar su huella y NO agrega librerias al cluster",
    "RS.MODELO_SHA256" in _setup and "az storage blob upload" in _setup
    and not re.search(r"scikit|sklearn|\"shap\"|numpy", _setup))

_vc = re.search(r"^EDAD_MAX_CONTEXTO_H_SIM\s*=\s*(\d+)", open(os.path.join(AQUI, "verificar_corrida.py"),
                encoding="utf-8").read(), re.M)
chk("verificar_corrida.py usa la misma edad maxima que reglas_score",
    bool(_vc) and int(_vc.group(1)) == RS.EDAD_MAX_CONTEXTO_H_SIM)

print("\nRESULTADO:", "TODO OK" if ok else "HAY FALLAS")
sys.exit(0 if ok else 1)
