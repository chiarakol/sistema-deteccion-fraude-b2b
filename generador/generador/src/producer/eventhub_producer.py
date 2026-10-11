import json
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal

from src.config import SCHEMA_VERSION, config

Destino = Literal["features", "ground_truth"]


class Publisher(ABC):
    @abstractmethod
    async def publish_batch(self, events: List[Dict[str, Any]], destino: Destino) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...


class ConsolePublisher(Publisher):
    """Modo local (DRY_RUN=true): sin red. Escribe el dataset en JSON Lines dentro de
    config.output_dir (un archivo por hub) e imprime UNA linea de resumen por lote."""

    def __init__(self, output_dir: str = None, verbose: bool = True, anexar: bool = False):
        output_dir = output_dir or os.path.join(os.getcwd(), config.output_dir)
        os.makedirs(output_dir, exist_ok=True)
        self.verbose = verbose
        modo = "a" if anexar else "w"
        self.features_path = os.path.join(output_dir, f"{config.event_hub.features_hub_name}.jsonl")
        self.ground_truth_path = os.path.join(output_dir, f"{config.event_hub.ground_truth_hub_name}.jsonl")
        self._f = open(self.features_path, modo, encoding="utf-8")
        self._g = open(self.ground_truth_path, modo, encoding="utf-8")
        if verbose:
            print(f"[DRY_RUN] Dataset local: {self.features_path} | {self.ground_truth_path}")

    async def publish_batch(self, events: List[Dict[str, Any]], destino: Destino) -> None:
        f = self._f if destino == "features" else self._g
        for evt in events:
            f.write(json.dumps(evt, ensure_ascii=False) + "\n")
        f.flush()
        if self.verbose and events:
            etiqueta = "eventos-features" if destino == "features" else "eventos-ground-truth"
            ultimo = events[-1].get("timestamp") or events[-1].get("timestamp_etiqueta")
            print(f"[DRY_RUN -> {etiqueta}] {len(events)} eventos (hasta {ultimo})")

    async def close(self) -> None:
        self._f.close()
        self._g.close()


class EventHubPublisher(Publisher):
    """Dos EventHubProducerClient (features, ground_truth) sobre el mismo namespace Basic.
    Sin cambios de infraestructura respecto a la version anterior: mismos hubs, mismas
    particiones. El sistema de deteccion nunca debe tener permiso de lectura sobre el
    hub de ground truth."""

    def __init__(self):
        from azure.eventhub.aio import EventHubProducerClient

        hub_names = {
            "features": config.event_hub.features_hub_name,
            "ground_truth": config.event_hub.ground_truth_hub_name,
        }
        if config.event_hub.use_managed_identity:
            from azure.identity.aio import DefaultAzureCredential

            if not config.event_hub.fully_qualified_namespace:
                raise ValueError("Falta EVENT_HUB_NAMESPACE cuando USE_MANAGED_IDENTITY=true.")
            credential = DefaultAzureCredential()
            self._clients = {
                k: EventHubProducerClient(
                    fully_qualified_namespace=config.event_hub.fully_qualified_namespace,
                    eventhub_name=n, credential=credential)
                for k, n in hub_names.items()
            }
        else:
            if not config.event_hub.connection_string:
                raise ValueError("Falta EVENT_HUB_CONNECTION_STRING (nivel NAMESPACE, sin EntityPath) "
                                 "o activa USE_MANAGED_IDENTITY=true con EVENT_HUB_NAMESPACE.")
            self._clients = {
                k: EventHubProducerClient.from_connection_string(
                    conn_str=config.event_hub.connection_string, eventhub_name=n)
                for k, n in hub_names.items()
            }

    async def _send_to(self, key: str, events: List[Dict[str, Any]]) -> None:
        from azure.eventhub import EventData

        client = self._clients[key]
        batch = await client.create_batch()
        for evt in events:
            data = EventData(json.dumps(evt))
            data.properties = {"schema_version": SCHEMA_VERSION}
            try:
                batch.add(data)
            except ValueError:
                # lote lleno: se envia y se abre otro (v1 descartaba el evento)
                await client.send_batch(batch)
                batch = await client.create_batch()
                batch.add(data)
        if len(batch) > 0:
            await client.send_batch(batch)

    async def publish_batch(self, events: List[Dict[str, Any]], destino: Destino) -> None:
        if events:
            await self._send_to(destino, events)

    async def close(self) -> None:
        for client in self._clients.values():
            await client.close()


def create_publisher() -> Publisher:
    return ConsolePublisher() if config.dry_run else EventHubPublisher()
