from typing import Protocol


class ObjectStorage(Protocol):
    """Extend this interface and its adapters when adding upload/delete operations."""

    async def download(self, reference: str) -> bytes: ...

    async def aclose(self) -> None: ...
