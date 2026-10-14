"""Pruebas en Python puro (sin Spark) de los jobs v3.  Uso:  python pruebas_jobs.py
Verifica: sintaxis de cada job, coherencia schema JSON del generador vs StructType, propiedades de
reglas_score (suma de contribuciones = score, decision, contexto), constantes compartidas.
NO ejecuta Spark: la ejecucion real en Databricks sigue pendiente."""
import ast, glob, json, os, random, re, sys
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

print("\nRESULTADO:", "TODO OK" if ok else "HAY FALLAS")
sys.exit(0 if ok else 1)
