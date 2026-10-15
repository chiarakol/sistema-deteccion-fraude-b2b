"""Prueba sin Azure de los reintentos del productor (Fase 5, 5.5).

    python -m src.producer.prueba_productor

Usa un cliente falso de Event Hubs (mismo contrato que EventHubProducerClient: create_batch,
send_batch, close) con fallas programadas, y una espera falsa (no duerme). Verifica que:
nada se pierde en silencio, un reintento no reenvia sub-lotes que ya habian salido, los
errores no reintentables no se reintentan, la espera crece x2 con tope, y el modo en vivo
cuenta lo no enviado. Sale con codigo 1 si algo falla.
"""
import asyncio
import json
import os
import subprocess
import sys
import tempfile

from azure.eventhub.exceptions import AuthenticationError, ConnectionLostError

from src.config import productor
from src.producer.eventhub_producer import (ConsolePublisher, EventHubPublisher, RegistroNoEnviados,
                                            con_reintentos)

CAPACIDAD = 400  # bytes por batch falso: ~3 eventos de prueba por sub-lote


class BatchFalso:
    def __init__(self):
        self.eventos, self.bytes = [], 0

    def add(self, data):
        n = len(data.body_as_str())
        if self.bytes + n > CAPACIDAD:
            raise ValueError("EventDataBatch has reached its size limit")
        self.eventos.append(json.loads(data.body_as_str()))
        self.bytes += n

    def __len__(self):
        return len(self.eventos)


class ClienteFalso:
    """fallas_envio: {numero_de_llamada_a_send_batch: excepcion} (1-based).
    fallas_create: idem para create_batch."""

    def __init__(self, fallas_envio=None, fallas_create=None):
        self.fallas_envio, self.fallas_create = fallas_envio or {}, fallas_create or {}
        self.n_envio = self.n_create = 0
        self.recibidos = []  # lo que "llego al hub"

    async def create_batch(self):
        self.n_create += 1
        if self.n_create in self.fallas_create:
            raise self.fallas_create[self.n_create]
        return BatchFalso()

    async def send_batch(self, batch):
        self.n_envio += 1
        if self.n_envio in self.fallas_envio:
            raise self.fallas_envio[self.n_envio]
        self.recibidos.extend(batch.eventos)

    async def close(self):
        pass


def eventos(n, relleno=60):
    return [{"event_id": f"e{i:03d}", "x": "a" * relleno} for i in range(n)]


def leer_registro(reg):
    if reg.ruta is None:
        return []
    reg.close()
    with open(reg.ruta, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def publicador(tmp, cliente):
    esperas = []

    async def dormir(s):
        esperas.append(s)

    pub = EventHubPublisher(clientes={"features": cliente, "ground_truth": ClienteFalso()}, dormir=dormir)
    pub._registro = RegistroNoEnviados(tmp)
    return pub, esperas


FALLOS = []


def chequear(nombre, cond, detalle=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {nombre}{'' if cond else ' -- ' + detalle}")
    if not cond:
        FALLOS.append(nombre)


def ids(evs):
    return [e["event_id"] for e in evs]


async def main():
    assert productor.intentos == 4 and productor.espera_inicial_seg == 1.0, \
        "la prueba asume los defaults (PRODUCTOR_INTENTOS=4, PRODUCTOR_ESPERA_INICIAL_SEG=1)"
    evs = eventos(10)

    print("1. Sin fallas")
    with tempfile.TemporaryDirectory() as tmp:
        cli = ClienteFalso()
        pub, esperas = publicador(tmp, cli)
        r = await pub.publish_batch(evs, "features")
        chequear("todo llega, una vez, en orden", ids(cli.recibidos) == ids(evs), ids(cli.recibidos))
        chequear("varios sub-lotes (la prueba ejercita la particion)", cli.n_envio >= 3, str(cli.n_envio))
        chequear("resultado 10/0 y sin archivo de no enviados",
                 (r.enviados, r.no_enviados, pub.ruta_no_enviados) == (10, 0, None), str(r))

    print("2. Falla transitoria en el sub-lote 2")
    with tempfile.TemporaryDirectory() as tmp:
        cli = ClienteFalso(fallas_envio={2: ConnectionLostError("red caida")})
        pub, esperas = publicador(tmp, cli)
        r = await pub.publish_batch(evs, "features")
        chequear("cada evento llega exactamente una vez (no se reenvia el sub-lote 1)",
                 sorted(ids(cli.recibidos)) == ids(evs), ids(cli.recibidos))
        chequear("una sola espera de 1 s", esperas == [1.0], str(esperas))
        chequear("resultado 10/0", (r.enviados, r.no_enviados) == (10, 0), str(r))

    print("3. Falla persistente en el sub-lote 2")
    with tempfile.TemporaryDirectory() as tmp:
        cli = ClienteFalso(fallas_envio={k: ConnectionLostError("red caida") for k in range(2, 6)})
        pub, esperas = publicador(tmp, cli)
        r = await pub.publish_batch(evs, "features")
        reg = leer_registro(pub.registro)
        enviados, perdidos = set(ids(cli.recibidos)), set(ids(e["evento"] for e in reg))
        chequear("enviados + no enviados = lote, sin solaparse",
                 enviados | perdidos == set(ids(evs)) and not enviados & perdidos, f"{enviados} {perdidos}")
        chequear("los sub-lotes 1 y 3+ salen igual", len(enviados) >= 6, str(len(enviados)))
        chequear("4 intentos con espera 1, 2, 4", esperas == [1.0, 2.0, 4.0], str(esperas))
        chequear("el registro anota destino, error e intentos",
                 all(e["destino"] == "features" and e["intentos"] == 4 and "ConnectionLostError" in e["error"]
                     for e in reg), str(reg[:1]))
        chequear("resultado cuadra con el registro",
                 (r.enviados, r.no_enviados) == (len(enviados), len(perdidos)), str(r))

    print("4. Error no reintentable (credenciales)")
    with tempfile.TemporaryDirectory() as tmp:
        cli = ClienteFalso(fallas_envio={k: AuthenticationError("clave invalida") for k in range(1, 20)})
        pub, esperas = publicador(tmp, cli)
        r = await pub.publish_batch(evs, "features")
        reg = leer_registro(pub.registro)
        chequear("no espera ni reintenta", esperas == [], str(esperas))
        chequear("todo va al registro con intentos=1",
                 r.no_enviados == 10 and len(reg) == 10 and all(e["intentos"] == 1 for e in reg), str(r))

    print("5. Un evento que no cabe ni solo en un batch")
    with tempfile.TemporaryDirectory() as tmp:
        cli = ClienteFalso()
        pub, esperas = publicador(tmp, cli)
        lote = evs[:4] + [{"event_id": "gigante", "x": "b" * 1000}] + evs[4:]
        r = await pub.publish_batch(lote, "features")
        reg = leer_registro(pub.registro)
        chequear("solo el gigante va al registro, sin reintentos",
                 ids(e["evento"] for e in reg) == ["gigante"] and reg[0]["intentos"] == 0 and esperas == [],
                 str(reg))
        chequear("el resto llega una vez, en orden", ids(cli.recibidos) == ids(evs), ids(cli.recibidos))
        chequear("resultado 10/1", (r.enviados, r.no_enviados) == (10, 1), str(r))

    print("6. Falla transitoria al preparar el lote (create_batch)")
    with tempfile.TemporaryDirectory() as tmp:
        cli = ClienteFalso(fallas_create={1: ConnectionLostError("sin enlace")})
        pub, esperas = publicador(tmp, cli)
        r = await pub.publish_batch(evs, "features")
        chequear("se reintenta y todo llega una vez",
                 sorted(ids(cli.recibidos)) == ids(evs) and esperas == [1.0], f"{ids(cli.recibidos)} {esperas}")

    print("7. Tope de la espera")
    esperas = []

    async def dormir(s):
        esperas.append(s)

    async def siempre_falla():
        raise ConnectionLostError("x")

    _, err, n = await con_reintentos(siempre_falla, 5, 1.0, 3.0, "tope", dormir)
    chequear("esperas 1, 2, 3, 3 y 5 intentos", esperas == [1.0, 2.0, 3.0, 3.0] and n == 5 and err is not None,
             f"{esperas} {n}")

    print("8. Modo en vivo: error no previsto del publisher")
    from src.main import _publicar

    class PublisherRoto(ConsolePublisher):
        async def publish_batch(self, events, destino):
            raise RuntimeError("bug")

    with tempfile.TemporaryDirectory() as tmp:
        pub = PublisherRoto(output_dir=tmp, verbose=False)
        pub._registro = RegistroNoEnviados(tmp)
        conteo = {d: {"publicados": 0, "no_enviados": 0} for d in ("features", "ground_truth")}
        await _publicar(pub, evs, "ground_truth", conteo)
        reg = leer_registro(pub.registro)
        await pub.close()
        chequear("el lote se cuenta y queda registrado",
                 conteo["ground_truth"] == {"publicados": 0, "no_enviados": 10} and len(reg) == 10, str(conteo))

    print("9. DRY_RUN: ConsolePublisher cuenta todo como enviado")
    with tempfile.TemporaryDirectory() as tmp:
        pub = ConsolePublisher(output_dir=tmp, verbose=False)
        r = await pub.publish_batch(evs, "features")
        await pub.close()
        chequear("10/0", (r.enviados, r.no_enviados) == (10, 0), str(r))

    print("10. Configuracion invalida falla fuerte")
    for var, val in (("PRODUCTOR_INTENTOS", "0"), ("PRODUCTOR_INTENTOS", "tres"),
                     ("PRODUCTOR_ESPERA_MAX_SEG", "0.5")):
        env = {**os.environ, var: val}
        p = subprocess.run([sys.executable, "-c", "import src.config"], env=env, capture_output=True, text=True)
        chequear(f"{var}={val} -> error", p.returncode != 0 and var in p.stderr, p.stderr[-200:])


if __name__ == "__main__":
    asyncio.run(main())
    print("\nTODO OK" if not FALLOS else f"\nFALLAN {len(FALLOS)}: {FALLOS}")
    sys.exit(1 if FALLOS else 0)
