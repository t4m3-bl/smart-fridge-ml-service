"""Generate stubs with package-correct imports, without modifying generated code."""

from pathlib import Path

from grpc_tools import protoc


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    return protoc.main(
        [
            "grpc_tools.protoc",
            f"-I{root / 'proto'}",
            f"--python_out={root}",
            f"--grpc_python_out={root}",
            str(root / "proto/app/generated/product.proto"),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
