#!/usr/bin/env python3
"""CPU-only integration and optional real local-browser smoke; never trains or downloads weights."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from PIL import Image, ImageDraw
import numpy as np
from adstyle.demo.fixtures import mock_config
from adstyle.demo.service import DemoService, load_upload
from adstyle.generation.types import GenerationOptions
from adstyle.utils.artifacts import write_json, sha256


def browser_smoke(service, output, product, port, executable):
    import app
    import httpx
    from playwright.sync_api import sync_playwright, expect

    server = app.launch_app(service, port=port, prevent_thread_lock=True)
    evidence = {
        "status": "NOT_RUN",
        "requests": "loopback only",
        "browser": "headless local Chrome, isolated context",
    }
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=str(executable), headless=True)
            page = browser.new_page(
                viewport={"width": 1440, "height": 1000}, device_scale_factor=1
            )
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{port}", wait_until="domcontentloaded")
            expect(page.locator("#mode_badge")).to_contain_text("CPU MOCK")
            page.locator("#product_upload input[type=file]").set_input_files(
                str(product)
            )
            status = page.locator("#workflow_status textarea")
            expect(status).to_have_value(re.compile("제품 업로드 완료"), timeout=30000)
            page.locator("#style_query textarea").fill("Warm geometric studio")
            page.locator("#search_button").click()
            expect(status).to_have_value(re.compile("검색 완료"), timeout=30000)
            page.screenshot(path=str(output / "ui-search.png"), full_page=True)
            # Default Top-1 exists; choose Top-2 to exercise the selection event.
            page.locator("#reference_select input").click()
            page.get_by_role("option").filter(has_text="Top 2").click()
            expect(status).to_have_value(re.compile("참조 선택 완료"), timeout=30000)
            page.get_by_text(
                "MOCK reference wiring — not real IP-Adapter", exact=True
            ).click()
            page.locator("#generate_button").click()
            expect(status).to_have_value(
                re.compile("CPU_MOCK.*reference"), timeout=60000
            )
            expect(page.locator("#result_preview img")).to_be_visible()
            page.screenshot(path=str(output / "ui-generated.png"), full_page=True)
            downloads = {}
            for selector, name in [
                ("#image_download", "image"),
                ("#metadata_download", "metadata"),
            ]:
                anchor = page.locator(selector + " a[download]").first
                url = anchor.get_attribute("href")
                if url.startswith("/"):
                    url = f"http://127.0.0.1:{port}" + url
                response = httpx.get(url)
                response.raise_for_status()
                target = output / (
                    "browser-download.png"
                    if name == "image"
                    else "browser-download.json"
                )
                target.write_bytes(response.content)
                downloads[name] = str(target.relative_to(ROOT))
            meta = json.loads((output / "browser-download.json").read_text())
            assert (
                meta["status"] == "CPU_MOCK" and meta["effective_mode"] == "reference"
            )
            assert (
                meta["opaque_product_max_abs_diff"] == 0 and meta["selected_image_id"]
            )
            with Image.open(output / "browser-download.png") as downloaded:
                assert downloaded.size == (512, 544)
            denied = httpx.get(
                f"http://127.0.0.1:{port}/gradio_api/file=" + str(ROOT / ".git/HEAD")
            )
            assert denied.status_code in (403, 404)
            # User-visible empty-query error, not stale results.
            page.locator("#style_query textarea").fill("")
            page.locator("#search_button").click()
            expect(status).to_have_value(re.compile("검색 실패"), timeout=30000)
            page.screenshot(path=str(output / "ui-input-error.png"), full_page=True)
            evidence.update(
                status="PASS",
                downloads=downloads,
                selected_image_id=meta["selected_image_id"],
                browser_errors=errors,
                file_access_denied_status=denied.status_code,
                snapshots=[
                    str((output / name).relative_to(ROOT))
                    for name in (
                        "ui-search.png",
                        "ui-generated.png",
                        "ui-input-error.png",
                    )
                ],
            )
            assert not errors, errors
            browser.close()
    finally:
        server.close()
        service.release()
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--clip-run",
        type=Path,
        help="Reuse a prior CPU_MOCK smoke run lora-index and adapter; never train again",
    )
    parser.add_argument(
        "--product",
        type=Path,
        help="Optional authorized local product; needs alpha, or existing CPU rembg model",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Exercise actual Gradio controls using an already installed browser",
    )
    parser.add_argument(
        "--browser-executable",
        type=Path,
        default=Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    )
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    started = time.perf_counter()
    output = (
        args.output
        or ROOT
        / "results/demo"
        / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid.uuid4().hex[:8]
        )
    ).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("output must remain in current repository")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": "1.0.0",
        "workflow_status": "CPU_MOCK",
        "status": "FAIL",
        "is_mock": True,
        "training": "NOT_RUN",
        "real_clip": "BLOCKED",
        "real_sd_ip": "BLOCKED",
        "gpu_used": False,
        "browser": {"status": "NOT_RUN"},
        "command": sys.argv,
        "cases": [],
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("gradio", "Pillow", "torch", "transformers", "peft")
        },
    }
    try:
        config = mock_config(output / "assets")
        if args.clip_run:
            from adstyle.search.retrieve import ModelPaths

            clip_run = args.clip_run.resolve()
            if not clip_run.is_relative_to(ROOT):
                raise ValueError("CLIP artifacts must remain in project")
            prior = json.loads((clip_run / "report.json").read_text())
            if prior.get("is_mock") is not True:
                raise ValueError(
                    "demo smoke only accepts explicitly mock CLIP artifacts"
                )
            index = clip_run / "lora-index"
            meta = json.loads((index / "index_meta.json").read_text())
            adapter = Path(prior["training"]["latest_checkpoint"]) / "adapter"
            if not adapter.is_absolute():
                adapter = ROOT / adapter
            provenance = json.loads((adapter / "adstyle_adapter.json").read_text())[
                "provenance"
            ]
            paths = ModelPaths(
                meta["base_model_id"],
                meta["base_model_revision"],
                adapter,
                meta["adapter_sha256"],
                meta["processor_revision"],
                is_mock=True,
                mock_seed=provenance["base_seed"],
            )
            config = replace(config, index_path=index, model_paths=paths)
            report["reused_clip_artifact"] = {
                "run": str(clip_run.relative_to(ROOT)),
                "adapter_sha256": meta["adapter_sha256"],
                "training_executed": False,
            }
        service = DemoService(config)
        fixture = output / "assets/product.png"
        cases = [("synthetic", fixture)]
        if args.product:
            cases.append(("user_product", args.product))
        session = service.search("Warm geometric studio")
        assert len(session.hits) == 5 and all(
            h.image_path.is_file() for h in session.hits
        )
        for name, path in cases:
            product = load_upload(path, [ROOT])
            outcome = service.generate(
                product,
                session.query,
                session,
                1,
                options=GenerationOptions(mode="reference"),
            )
            fg = np.asarray(outcome.product_canvas.foreground_rgba)
            actual = np.asarray(outcome.result.image)
            assert np.array_equal(
                fg[:, :, :3][fg[:, :, 3] == 255], actual[fg[:, :, 3] == 255]
            )
            again = service.generate(
                product,
                session.query,
                session,
                1,
                options=GenerationOptions(mode="reference"),
            )
            assert outcome.result.image.tobytes() == again.result.image.tobytes()
            panels = [
                product.convert("RGB"),
                outcome.reference,
                outcome.product_canvas.foreground_rgba.convert("RGB"),
                outcome.product_canvas.repaint_mask.convert("RGB"),
                outcome.result.image,
            ]
            sheet = Image.new("RGB", (1280, 300), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (label, im) in enumerate(
                zip(
                    [
                        "Original",
                        "Reference fixture",
                        "Placed product",
                        "White = regenerate",
                        "CPU MOCK result",
                    ],
                    panels,
                )
            ):
                im = im.copy()
                im.thumbnail((256, 256))
                sheet.paste(im, (i * 256, 40))
                draw.text((i * 256 + 5, 12), label, fill="black")
            sheet.save(output / f"{name}-comparison.png")
            report["cases"].append(
                {
                    "name": name,
                    "status": outcome.result.status,
                    "alpha_source": outcome.result.metadata["alpha_source"],
                    "input_sha256": sha256(path),
                    "selected_image_id": outcome.result.metadata["selected_image_id"],
                    "opaque_product_max_abs_diff": outcome.result.metadata[
                        "opaque_product_max_abs_diff"
                    ],
                    "seed_reproducible": True,
                    "metadata": str(outcome.metadata_file.relative_to(ROOT)),
                }
            )
        import app

        ui = app.create_app(service)
        # Gradio has Infinity defaults; preserve them as strings in a strict JSON snapshot.
        snapshot = json.loads(
            json.dumps(
                ui.get_config_file(),
                default=lambda obj: getattr(obj, "__qualname__", type(obj).__name__),
            ),
            parse_constant=str,
        )
        write_json(output / "ui-config-snapshot.json", snapshot)
        if args.browser:
            report["browser"] = browser_smoke(
                service, output, fixture, args.port, args.browser_executable
            )
        report["status"] = "PASS"
        report["readiness"] = service.readiness()
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if "service" in locals():
            service.release()
        report["elapsed_seconds"] = time.perf_counter() - started
        write_json(output / "report.json", report)
        print(
            json.dumps(
                {"status": report["status"], "report": str(output / "report.json")},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
