"""CLI entrypoint for running Vektor backend server."""

from __future__ import annotations

import argparse
import logging

import uvicorn

from .config import VektorConfig
from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Vektor Edge-Distilled Autonomous Robotics Server")
    parser.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: 8780)")
    parser.add_argument("--sim", action="store_true", help="Force Digital Twin simulation mode")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(name)s: %(message)s")
    cfg = VektorConfig()
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.sim:
        cfg.sim = True

    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
