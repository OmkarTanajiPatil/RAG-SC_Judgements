"""Application entry point for RAG Supreme Court Judgements."""

from core.logger import get_logger
from ingestion.pipeline import main as run_ingestion_cli

logger = get_logger(__name__)


def main() -> None:
    logger.info("Starting RAG Supreme Court Judgements application")
    run_ingestion_cli()


if __name__ == "__main__":
    main()
