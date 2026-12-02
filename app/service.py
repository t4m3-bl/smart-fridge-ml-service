import asyncio

from app.config import Settings
from app.errors import ServiceError
from app.images.preprocessing import prepare_image
from app.llm.client import ProductModel
from app.schemas import ProductInfo
from app.storage.base import ObjectStorage


class RecognitionService:
    def __init__(self, storage: ObjectStorage, model: ProductModel, settings: Settings):
        self.storage = storage
        self.model = model
        self.settings = settings

    async def recognize(self, image_keys: list[str]) -> ProductInfo:
        if not 1 <= len(image_keys) <= self.settings.max_images:
            raise ServiceError("invalid_argument", f"Expected 1..{self.settings.max_images} images")
        if any(not key.strip() or len(key) > self.settings.max_key_length for key in image_keys):
            raise ServiceError("invalid_argument", "Image references are empty or too long")
        images = []
        # Sequential preparation limits peak memory and preserves photograph order.
        for key in image_keys:
            data = await self.storage.download(key)
            images.append(await asyncio.to_thread(prepare_image, data, self.settings.image))
        return await self.model.recognize(images)
