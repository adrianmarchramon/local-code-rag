"""Phase 6, Step 4: the service's logs never carry an exception's message.

:class:`~src.logging_config.JsonFormatter` writes ``exc_type`` and ``exc_message`` for a record
with ``exc_info``; it does not censor the message. In a long-running service the frameworks log
exceptions themselves (Uvicorn's "Exception in ASGI application", Starlette re-raising after a
500, asyncio's "Task exception was never retrieved"), and a message may carry a request value.
:class:`ExceptionScrubber` sits on the JSON handler: it keeps the exception's type, as the
``exc_type`` field, and drops its message and traceback before the record is formatted.

:func:`install` adds it once to the handler that :func:`~src.logging_config.configure_logging`
installed (idempotent; a no-op when there is none).
"""

from __future__ import annotations

import logging
from typing import Final

from src.logging_config import JSON_HANDLER_NAME

SCRUBBED: Final = "[message removed]"


class ExceptionScrubber(logging.Filter):
    """Keep the exception's type; drop its message and traceback (see the module docstring)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info is not None and record.exc_info[0] is not None:
            record.__dict__["exc_type"] = record.exc_info[0].__name__
            record.__dict__["exc_message"] = SCRUBBED
            record.exc_info = None
            record.exc_text = None
            record.stack_info = None
        return True


def install() -> bool:
    """Add the scrubber to the JSON handler on the root logger; ``True`` when it is there."""
    for handler in logging.getLogger().handlers:
        if handler.get_name() == JSON_HANDLER_NAME:
            if not any(isinstance(f, ExceptionScrubber) for f in handler.filters):
                handler.addFilter(ExceptionScrubber())
            return True
    return False
