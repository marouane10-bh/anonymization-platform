"""Audit trail: who did what to which object. Identifiers only, never names or content."""

import logging

from app.database.repository import Repository

logger = logging.getLogger("audit")


class AuditLogger:
    def __init__(self, repository: Repository) -> None:
        self._repository = repository

    def record(
        self,
        action: str,
        actor_id: str | None = None,
        object_id: str | None = None,
        outcome: str = "success",
    ) -> None:
        self._repository.add_event(actor_id, action, object_id, outcome)
        logger.info("action=%s actor=%s object=%s outcome=%s", action, actor_id, object_id, outcome)
