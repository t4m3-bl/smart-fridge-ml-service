"""Usage: python -m scripts.client_example products/front.jpg products/back.jpg"""

import argparse
import asyncio
import json

import grpc

from app.generated import product_pb2, product_pb2_grpc


async def run(address: str, keys: list[str]) -> None:
    async with grpc.aio.insecure_channel(address) as channel:
        stub = product_pb2_grpc.ProductRecognitionServiceStub(channel)
        response = await stub.RecognizeProduct(
            product_pb2.RecognizeProductRequest(image_keys=keys), timeout=180
        )
        result = {"name": response.name, "category": response.category}
        for field in ("production_date", "expiry_date"):
            result[field] = getattr(response, field)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_keys", nargs="+")
    parser.add_argument("--address", default="127.0.0.1:50051")
    args = parser.parse_args()
    asyncio.run(run(args.address, args.image_keys))
