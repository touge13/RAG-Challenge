import asyncio

from .config import make_cfg
from .pipeline import run_pipeline


def main():
    cfg = make_cfg()
    try:
        loop = asyncio.get_running_loop()
        return asyncio.create_task(run_pipeline(cfg))
    except RuntimeError:
        return asyncio.run(run_pipeline(cfg))


if __name__ == "__main__":
    main()
