"""REST API contract for the m4ker frontend, on the CPU_MOCK fixture only."""

from dataclasses import replace
import io
import json

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from adstyle.demo.api import ApiSettings, create_api
from adstyle.demo.service import DemoService


@pytest.fixture
def client(tmp_path):
    from adstyle.demo.fixtures import mock_config

    config = mock_config(tmp_path / "assets")
    config = replace(config, rembg_model=None, upload_dir=tmp_path / "uploads")
    service = DemoService(config)
    product = (config.index_path.parent / "product.png").read_bytes()
    return TestClient(create_api(service)), product


def test_readiness_and_health(client):
    c, _ = client
    assert c.get("/api/health").json() == {"ok": True, "mock": True}
    body = c.get("/api/readiness").json()
    assert body["mock"] is True
    assert body["readiness"]["search"]["status"] == "CPU_MOCK"
    assert body["readiness"]["text_only"]["status"] == "CPU_MOCK"
    assert "복사" in body["warning"]


def test_search_reference_generate_and_outputs(client):
    c, product = client
    found = c.post("/api/search", json={"query": "Warm geometric studio"}).json()
    assert found["status"] == "CPU_MOCK" and len(found["hits"]) == 5
    assert "image_path" not in json.dumps(found)  # never leak server paths
    thumb = c.get(found["hits"][1]["thumbnail_url"])
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"

    out = c.post(
        "/api/generate",
        data={
            "query": found["query"],
            "session_id": found["session_id"],
            "selected": "1",
            "mode": "reference",
            "steps": "4",
        },
        files={"product": ("p.png", product, "image/png")},
    )
    assert out.status_code == 200, out.text
    res = out.json()
    assert res["status"] == "CPU_MOCK" and res["effective_mode"] == "reference"
    assert res["metadata"]["selected_image_id"] == found["hits"][1]["image_id"]
    img = c.get(res["result_url"])
    assert img.status_code == 200
    assert Image.open(io.BytesIO(img.content)).size == (512, 544)
    for key in ("metadata_url", "foreground_url", "keep_mask_url", "repaint_mask_url"):
        assert c.get(res[key]).status_code == 200


def test_errors_are_400_json_and_paths_are_guarded(client):
    c, product = client
    r = c.post("/api/search", json={"query": "  "})
    assert r.status_code == 400 and "error" in r.json()
    r = c.post("/api/search", json={"query": "따뜻한 카페"})  # no translator configured
    assert r.status_code == 400 and "English" in r.json()["error"]
    assert c.get("/api/search/nope/reference/0").status_code == 400
    r = c.post(
        "/api/generate",
        data={"query": "studio", "mode": "reference"},
        files={"product": ("p.png", product, "image/png")},
    )
    assert r.status_code == 400
    r = c.post(
        "/api/generate",
        data={"query": "studio"},
        files={"product": ("p.txt", b"not an image", "text/plain")},
    )
    assert r.status_code == 400
    assert c.get("/api/outputs/../../etc/passwd").status_code == 404
    assert c.get("/api/outputs/REAL-" + "0" * 32 + "/secret.txt").status_code == 404


def test_cors_allows_localhost_only_by_default(client):
    c, _ = client
    ok = c.get("/api/health", headers={"Origin": "http://127.0.0.1:5500"})
    assert ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:5500"
    bad = c.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_front_dir_is_served_at_root(client, tmp_path):
    _, _ = client
    from adstyle.demo.fixtures import mock_config

    front = tmp_path / "front"
    (front / "JS").mkdir(parents=True)
    (front / "m4ker_startpage.html").write_text("<html>start</html>")
    (front / "JS" / "a.js").write_text("1")
    config = replace(mock_config(tmp_path / "assets"), rembg_model=None)
    c = TestClient(create_api(DemoService(config), ApiSettings(front_dir=front)))
    assert "start" in c.get("/").text
    assert c.get("/JS/a.js").text == "1"
    assert c.get("/api/health").json()["ok"] is True


def test_quality_controls_are_recorded_and_can_be_disabled(client):
    c, product = client
    for enabled in (True, False):
        response = c.post('/api/generate', data={
            'query': 'warm studio', 'enhance_prompt': str(enabled).lower(),
            'feather_radius': '1.5', 'product_scale': '0.55', 'center_y': '0.58',
        }, files={'product': ('p.png', product, 'image/png')})
        assert response.status_code == 200, response.text
        meta = response.json()['metadata']
        assert meta['source_prompt'] == 'warm studio'
        assert ('soft contact shadow' in meta['prompt']) is enabled
        assert meta['placement']['feather_radius'] == 1.5
        assert ('floating' in meta['options']['negative_prompt']) is enabled
    response = c.post('/api/generate', data={'query': 'studio', 'feather_radius': 'nan'},
                      files={'product': ('p.png', product, 'image/png')})
    assert response.status_code == 400
