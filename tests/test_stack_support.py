"""Helpers of ``tests/stack_support.py`` that need no Docker, checked in ``make check``.

The ``docker`` tests compare the local images before and after ``docker compose up``. Docker
prints images created in the same second in any order (2026-12-13, ``make test-docker``: the
same five images, two lines swapped), so the comparison sorts the lines and keeps duplicates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from stack_support import image_listing

A: Final = "sha256:" + "a" * 64
B: Final = "sha256:" + "b" * 64
C: Final = "sha256:" + "c" * 64


def test_the_image_listing_ignores_the_order_docker_prints() -> None:
    assert image_listing(f"{A}\n{B}\n{C}\n") == image_listing(f"{B}\n{A}\n{C}\n")


def test_the_image_listing_still_sees_an_added_removed_or_rebuilt_image() -> None:
    before = image_listing(f"{A}\n{B}\n")
    assert image_listing(f"{A}\n{B}\n{C}\n") != before  # pulled or built
    assert image_listing(f"{A}\n") != before  # removed
    assert image_listing(f"{A}\n{C}\n") != before  # rebuilt under the same tag


def test_the_image_listing_keeps_duplicate_lines() -> None:
    """A second tag on an existing image prints its ID again: that line must still count."""
    assert image_listing(f"{A}\n{A}\n{B}\n") != image_listing(f"{A}\n{B}\n")


def test_the_up_test_compares_the_sorted_listing() -> None:
    source = Path(__file__).with_name("test_docker_compose.py").read_text(encoding="utf-8")
    body = source.split("def test_up_starts_healthy_without_pulling_or_building", 1)[1]
    body = body.split("\ndef ", 1)[0]
    assert body.count("image_ids()") == 2
    assert '"images"' not in body  # no raw `docker images` output compared byte for byte
