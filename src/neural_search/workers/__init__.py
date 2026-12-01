"""Celery workers for async processing."""

from neural_search.workers.celery_app import celery_app
from neural_search.workers.tasks import (
    batch_index_task,
    delete_documents_task,
    index_documents_task,
)

__all__ = [
    "batch_index_task",
    "celery_app",
    "delete_documents_task",
    "index_documents_task",
]
