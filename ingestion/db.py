"""PostgreSQL storage layer for ingested documents using SQLAlchemy."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from dotenv import load_dotenv
from sqlalchemy import BigInteger, DateTime, Index, Integer, String, create_engine, select, text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from core.exception import from_current_exception
from core.logger import get_logger
from ingestion.models import ExtractedDocument, IngestionStatus, JudgementMetadata

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for ingestion tables."""


class DocumentORM(Base):
    """PostgreSQL ``documents`` table matching the ingestion architecture."""

    __tablename__ = "documents"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    file_type: Mapped[str] = mapped_column(String(10), nullable=False, default="PDF")
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    doc_metadata: Mapped[dict[str, Any] | None] = mapped_column("metadata", JSONB, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default=IngestionStatus.PENDING.value)
    total_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_documents_hash", "file_hash"),
        Index("idx_documents_status", "status"),
        Index("idx_documents_metadata", "metadata", postgresql_using="gin"),
    )


def build_postgres_url(pg_config: dict[str, Any]) -> str:
    """Build a SQLAlchemy PostgreSQL connection URL from config and environment."""
    load_dotenv()
    host = pg_config.get("host", "127.0.0.1")
    port = pg_config.get("port", 5438)
    database = pg_config.get("database", "rag_db")
    user = pg_config.get("user", "rag_user")
    password_env = pg_config.get("password_env", "POSTGRES_PASSWORD")
    password = os.getenv(password_env, "")

    if not password:
        raise ValueError(f"Database password environment variable {password_env!r} is not set")

    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"


class PostgresRepository:
    """Repository for managing document records in PostgreSQL."""

    def __init__(self, pg_config: dict[str, Any]) -> None:
        url = build_postgres_url(pg_config)
        self.engine = create_engine(url, pool_pre_ping=True)
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        logger.info(
            "PostgreSQL engine configured for %s:%s/%s",
            pg_config.get("host", "127.0.0.1"),
            pg_config.get("port", 5438),
            pg_config.get("database", "rag_db"),
        )

    def create_tables(self) -> None:
        """Create the ``documents`` table and indexes if they do not exist."""
        try:
            Base.metadata.create_all(self.engine)
            with self.engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS idx_documents_year "
                        "ON documents ((metadata->>'year'))"
                    )
                )
            logger.info("Verified PostgreSQL 'documents' table and indexes")
        except Exception as exc:
            logger.error("Failed to create PostgreSQL tables: %s", exc)
            raise from_current_exception("Failed to initialize PostgreSQL tables") from exc

    def check_duplicate(self, file_hash: str) -> bool:
        """Return ``True`` if a document with ``file_hash`` already exists."""
        with self._session_factory() as session:
            stmt = select(DocumentORM.id).where(DocumentORM.file_hash == file_hash).limit(1)
            return session.execute(stmt).scalar_one_or_none() is not None

    def insert_document(
        self,
        document: ExtractedDocument,
        status: IngestionStatus = IngestionStatus.PROCESSING,
        metadata: JudgementMetadata | None = None,
    ) -> UUID:
        """Insert a new document row and return its generated UUID."""
        doc_id = uuid4()
        meta_dict = metadata.model_dump(mode="json") if metadata else None
        row = DocumentORM(
            id=doc_id,
            filename=document.filename,
            file_path=str(document.file_path),
            file_hash=document.file_hash,
            file_type=document.file_type,
            file_size=document.file_size,
            doc_metadata=meta_dict,
            status=status.value,
            total_pages=document.total_pages,
        )
        with self._session_factory() as session:
            session.add(row)
            session.commit()
        logger.debug("Inserted document | id=%s | filename=%s | status=%s", doc_id, document.filename, status.value)
        return doc_id

    def update_metadata(self, doc_id: UUID, metadata: JudgementMetadata) -> None:
        """Persist extracted ``JudgementMetadata`` JSONB for ``doc_id``."""
        with self._session_factory() as session:
            row = session.get(DocumentORM, doc_id)
            if row is None:
                raise KeyError(f"Document not found in PostgreSQL: {doc_id}")
            row.doc_metadata = metadata.model_dump(mode="json")
            row.updated_at = datetime.now(timezone.utc)
            session.commit()
        logger.debug("Updated metadata | id=%s", doc_id)

    def update_status(self, doc_id: UUID, status: IngestionStatus) -> None:
        """Update the ingestion ``status`` for ``doc_id``."""
        with self._session_factory() as session:
            row = session.get(DocumentORM, doc_id)
            if row is None:
                raise KeyError(f"Document not found in PostgreSQL: {doc_id}")
            row.status = status.value
            row.updated_at = datetime.now(timezone.utc)
            session.commit()
        logger.debug("Updated status | id=%s | status=%s", doc_id, status.value)

    def clear_all_documents(self) -> int:
        """Delete all document records from PostgreSQL and return count deleted."""
        with self._session_factory() as session:
            stmt = select(DocumentORM)
            rows = session.scalars(stmt).all()
            count = len(rows)
            for row in rows:
                session.delete(row)
            session.commit()
            logger.info("Cleared %d document records from PostgreSQL 'documents' table", count)
            return count
