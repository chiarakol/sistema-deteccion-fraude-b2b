"""4.1c: ejecuta capa5_shap_lite.main() en local con Spark/Blob/dbutils FALSOS, sobre las filas que
CADS escribiria (mismo armado que capa3_cads: x_modelo, score_heuristica, factores) para una replica,
+ una fila sin x_modelo (anterior a 4.1b). Detecta errores de capa5 sin Azure; NO prueba Spark real.

uso: python src/validacion/simular_capa5_local.py <replica_dir> [n_filas]"""
import builtins, json, os, sys, types, time
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
JOBS = os.path.join(REPO, "ReposDoc", "Jobs")
rep, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 400
os.environ.update(PIPELINE_SRC=JOBS, PIPELINE_ENTORNO="test", STORAGE_ACCOUNT="cuentaprueba")
sys.path.insert(0, JOBS)
import reglas_score as RS, modelo_riesgo as MR  # noqa

DATOS = open(os.path.join(REPO, "docs", "modelo_fase4", RS.MODELO_BLOB_NAME), "rb").read()
M = MR.cargar(DATOS, RS.MODELO_SHA256)


class Row(dict):
    def asDict(self, recursive=False):
        return dict(self)


ev = [json.loads(l) for l in open(os.path.join(rep, "eventos-features.jsonl"), encoding="utf-8")][:n]
X = MR.matriz(ev, M)
p = MR.puntuar_matriz(X, M)
filas = []
for k, e in enumerate(ev):
    fac = RS.calcular_factores(e, {}, {})
    r = Row(event_id=e["event_id"], comprador_id=e["comprador_id"], proveedor_id=e["proveedor_id"],
            timestamp_evento=None, score_riesgo=float(p[k]), decision=RS.decidir(float(p[k]), 0.5),
            score_heuristica=RS.calcular_score(fac), modelo_version=RS.MODELO_VERSION,
            x_modelo=[None if np.isnan(v) else float(v) for v in X[k]], **{f: bool(fac[f]) for f in RS.PESOS})
    filas.append(r)
filas.append(Row(filas[0], event_id="viejo", x_modelo=None, modelo_version=None))  # fila previa a 4.1b
ESCRITO = {}


class DF:
    def __init__(self, filas): self.filas = filas
    def join(self, *a, **k): raise RuntimeError("tabla de explicaciones inexistente")  # primera corrida
    def select(self, *a): return self
    def limit(self, n): return self
    def collect(self): return self.filas
    def withColumn(self, *a): return self
    @property
    def write(self): return self
    def format(self, *a): return self
    def mode(self, *a): return self
    def option(self, *a): return self
    def save(self, ruta): ESCRITO["ruta"] = ruta


class Lector:
    def format(self, *a): return self
    def load(self, ruta):
        if "explicaciones" in ruta:
            raise RuntimeError("no existe")
        return DF(filas)


class Spark:
    read = Lector()
    def createDataFrame(self, filas, esquema):
        assert all(len(f) == len(esquema.fields) for f in filas), "fila != esquema"
        ESCRITO["filas"], ESCRITO["esquema"] = filas, [c.name for c in esquema.fields]
        return DF(filas)


def mod(nombre, **attrs):
    m = types.ModuleType(nombre); m.__dict__.update(attrs); sys.modules[nombre] = m; return m


class _T:
    def __init__(self, *a, **k): self.a = a; self.name = a[0] if a else None; self.fields = a[0] if a else []


mod("pyspark"); mod("pyspark.sql", SparkSession=types.SimpleNamespace(builder=types.SimpleNamespace(
    appName=lambda *a: types.SimpleNamespace(getOrCreate=lambda: Spark()))))
mod("pyspark.sql.functions", current_timestamp=lambda: None)
mod("pyspark.sql.types", StructType=_T, StructField=_T, StringType=_T, DoubleType=_T, TimestampType=_T, ArrayType=_T)
blob = types.SimpleNamespace(download_blob=lambda nombre: types.SimpleNamespace(readall=lambda: DATOS))
mod("azure"); mod("azure.storage"); mod("azure.storage.blob", BlobServiceClient=types.SimpleNamespace(
    from_connection_string=lambda c: types.SimpleNamespace(get_container_client=lambda n: blob)))
builtins.dbutils = types.SimpleNamespace(secrets=types.SimpleNamespace(get=lambda **k: "x"))

import capa5_shap_lite as C5  # noqa
t = time.perf_counter()
C5.main()
print(f"-- {len(ESCRITO['filas'])} filas escritas en {ESCRITO['ruta']} en {time.perf_counter() - t:.1f} s; "
      f"columnas nuevas: {[c for c in ESCRITO['esquema'] if c.startswith('shap') or c in ('score_heuristica', 'modelo_version')]}")
f0 = ESCRITO["filas"][0]
print("-- ejemplo shap_top:", f0[-2])
