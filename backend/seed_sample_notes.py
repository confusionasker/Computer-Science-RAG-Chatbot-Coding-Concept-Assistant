"""Ingest the bundled sample Computer Science study notes into ChromaDB.

Usage:
    cd backend
    python seed_sample_notes.py
"""

from __future__ import annotations

from pathlib import Path

from app.config import configure_logging, get_settings
from app.dependencies import init_services
from app.routes.upload import ingest_file_bytes

SAMPLE_FILES = [
    ("dsa_core_notes.txt", "Data Structures and Algorithms"),
    ("dbms_core_notes.txt", "Database Management Systems"),
    ("operating_systems_notes.txt", "Operating Systems"),
    ("computer_networks_notes.txt", "Computer Networks"),
    ("python_oop_notes.txt", "Object-Oriented Programming"),
]


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    services = init_services(settings)

    sample_dir = Path(__file__).resolve().parent / "data" / "sample_notes"
    print(f"Seeding sample notes from: {sample_dir}\n")

    for filename, subject in SAMPLE_FILES:
        file_path = sample_dir / filename
        if not file_path.exists():
            print(f"[SKIP] Missing file: {file_path}")
            continue
        result = ingest_file_bytes(
            services=services,
            raw_bytes=file_path.read_bytes(),
            original_filename=filename,
            subject=subject,
        )
        print(f"[{result.status.upper():9}] {result.filename} ({subject}) -> {result.message}")

    print(f"\nDone. Total documents={services.storage.count_documents()} | Total vectors={services.chroma.count()}")


if __name__ == "__main__":
    main()
