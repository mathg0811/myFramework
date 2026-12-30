"""``visionarch ingest``: copy recordings into the store and describe them."""

from __future__ import annotations

from pathlib import Path

from visionarch.adapters.coco_files import CocoFiles
from visionarch.adapters.files import write_document
from visionarch.apps.parts import Workshop
from visionarch.apps.settings import Entry, File, load
from visionarch.modules.data import IngestItem, ingest
from visionarch.shared.types import Label, License

IMPORTERS = {"coco": CocoFiles}


class IngestConfig(File):
    """Either a list of recordings, or an importer that also brings labels."""

    output: str
    items: tuple[IngestItem, ...] = ()
    importer: Entry | None = None
    license: License = License.UNKNOWN  # of everything the importer brings
    remote_allowed: bool = False
    rights_note: str = ""


def main(path: str) -> dict[str, object]:
    """Writes ``samples.json`` and ``labels.json`` into the output folder."""
    config = load(IngestConfig, path)
    workshop = Workshop(config.project, config.machine)
    items, labels = list(config.items), list[Label]()
    if config.importer is not None:
        rights = (config.license, config.remote_allowed, config.rights_note)
        for found in workshop.part(config.importer, dict(IMPORTERS)).read():
            items.append(IngestItem(found.sample_id, found.sample_id, found.uris, *rights))
            labels += found.labels
    samples = ingest(tuple(items), workshop.store)
    write_document(Path(config.output) / "samples.json", samples)
    write_document(Path(config.output) / "labels.json", tuple(labels))
    return {"samples": len(samples), "labels": len(labels), "output": config.output}
