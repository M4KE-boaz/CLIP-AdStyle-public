"""REST API server for the m4ker web frontend (M4KE-boaz/Front).

Examples (repository root):
  .venv/bin/python server.py --mock --front-dir ../Front
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python server.py \
      --config configs/demo-versions-cpu.json --front-dir ../Front
Then open http://127.0.0.1:8000/  (API docs: /api/docs)
"""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from adstyle.demo.api import ApiSettings, create_api
from adstyle.demo.service import DemoConfig, DemoService


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mock", action="store_true", help="Explicitly marked CPU fixture mode")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/demo.json")
    parser.add_argument("--gpu-approved", action="store_true", help="Records prior explicit approval for real GPU generation")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--front-dir", type=Path, default=None, help="Serve the Front repo at / (same origin, no CORS needed)")
    parser.add_argument("--allow-origin", action="append", default=[], help="Extra CORS origin (localhost/127.0.0.1 are always allowed)")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("WARNING: API has no authentication; binding beyond localhost exposes it.", file=sys.stderr)

    if args.mock:
        from adstyle.demo.fixtures import mock_config

        config = mock_config()
    else:
        config = DemoConfig.from_file(args.config, gpu_approved=args.gpu_approved)
    config.upload_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    service = DemoService(config)
    app = create_api(
        service,
        ApiSettings(allow_origins=tuple(args.allow_origin), front_dir=args.front_dir),
    )
    import uvicorn

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # One worker: DemoService holds models in-process and serializes model calls.
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
