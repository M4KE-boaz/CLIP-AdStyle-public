"""Local workflow boundary. Model paths are operator config, never user text."""

from dataclasses import dataclass, field, asdict, replace
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import threading
import uuid
import warnings
from PIL import Image, ImageOps, ImageDraw, UnidentifiedImageError
from adstyle.generation.composite import prepare_product
from adstyle.generation.masks import LocalRembg
from adstyle.generation.pipeline import (
    generate_ad,
    save_result,
    image_digest,
    MockDiffusionBackend,
)
from adstyle.generation.types import CanvasConfig, GenerationOptions, GenerationError
from adstyle.generation.reference_clean import (
    CleanConfig,
    ReferenceCleanCache,
    clean_reference,
)
from adstyle.search.retrieve import (
    ModelPaths,
    SearchResult,
    retrieve_styles,
    load_index,
    release_search_models,
)
from adstyle.utils.artifacts import ROOT, sha256, write_json, object_hash


class DemoError(ValueError):
    """Actionable user-facing input/readiness error."""


def validate_query(query):
    if not isinstance(query, str) or not query.strip():
        raise DemoError("스타일 문장을 입력하세요. English only.")
    query = query.strip()
    if len(query) > 1000:
        raise DemoError(
            "스타일 문장이 너무 깁니다. CLIP 77-token 제한에 맞춰 줄여 주세요."
        )
    if any(
        "\uac00" <= c <= "\ud7af"
        or "\u1100" <= c <= "\u11ff"
        or "\u3130" <= c <= "\u318f"
        for c in query
    ):
        raise DemoError(
            "English only: 한국어 번역/검색 품질은 검증하지 않았습니다. 영어 문장을 입력하세요."
        )
    return query


def load_upload(value, allowed_roots, max_bytes=20 * 1024**2, max_pixels=20_000_000):
    if not isinstance(value, (str, Path)) or not str(value):
        raise DemoError("제품 이미지 파일을 업로드하세요.")
    path = Path(value).resolve()
    if not any(path.is_relative_to(Path(r).resolve()) for r in allowed_roots):
        raise DemoError("허용되지 않은 업로드 경로입니다.")
    if not path.is_file() or path.stat().st_size > max_bytes:
        raise DemoError("이미지 파일이 없거나 20 MB 제한을 초과했습니다.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as im:
                if (
                    im.format not in ("PNG", "JPEG", "WEBP")
                    or getattr(im, "n_frames", 1) != 1
                ):
                    raise DemoError("단일 PNG/JPEG/WebP 이미지가 필요합니다.")
                if im.width * im.height > max_pixels:
                    raise DemoError("이미지가 20 megapixel 제한을 초과했습니다.")
                im.load()
                result = ImageOps.exif_transpose(im).convert("RGBA").copy()
        return result
    except (
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise DemoError(
            "이미지 파일을 읽을 수 없습니다. 손상/형식을 확인하세요."
        ) from exc


def local_path(value, root):
    if value is None:
        return None
    path = (root / Path(value)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise DemoError("모델/출력 경로는 현재 프로젝트 안에 있어야 합니다.")
    return path


@dataclass(frozen=True)
class SearchVersion:
    """One selectable CLIP search model: an adapter (or explicit baseline) plus its own index."""

    name: str
    label: str
    index_path: Path
    model_paths: ModelPaths
    baseline: bool = False


@dataclass(frozen=True)
class DemoConfig:
    root: Path = ROOT
    mock: bool = False
    index_path: Path | None = None
    model_paths: ModelPaths | None = None
    rembg_model: Path | None = None
    sd_dir: Path | None = None
    sd_revision: str | None = None
    ip_dir: Path | None = None
    ip_revision: str | None = None
    reference_validation: Path | None = None
    gpu_approved: bool = False
    output_dir: Path = ROOT / "results/demo/outputs"
    upload_dir: Path = ROOT / ".cache/gradio-demo"
    translation_model: str | None = None
    translation_revision: str | None = None
    search_versions: tuple[SearchVersion, ...] = ()
    # A1: cache of product-erased gallery references (scripts/clean_references.py).
    reference_clean_dir: Path = ROOT / "results/reference-clean"

    @classmethod
    def from_file(cls, path, *, gpu_approved=False):
        data = json.loads(Path(path).read_text())
        if data.get("schema_version") != "1.0.0":
            raise DemoError("지원하지 않는 demo config version")
        allowed = {
            "schema_version",
            "mock",
            "index_path",
            "model_paths",
            "rembg_model",
            "sd_dir",
            "sd_revision",
            "ip_dir",
            "ip_revision",
            "reference_validation",
            "output_dir",
            "upload_dir",
            "translation_model",
            "translation_revision",
            "search_versions",
            "reference_clean_dir",
        }
        if set(data) - allowed:
            raise DemoError("알 수 없는 demo config 필드")
        if type(data.get("mock", False)) is not bool:
            raise DemoError("mock must be boolean")
        model = data.pop("model_paths", None)
        versions = tuple(
            _parse_version(v) for v in data.pop("search_versions", None) or ()
        )
        if len({v.name for v in versions}) != len(versions):
            raise DemoError("search_versions name 중복")
        data.pop("schema_version")
        for key in (
            "index_path",
            "rembg_model",
            "sd_dir",
            "ip_dir",
            "reference_validation",
            "output_dir",
            "upload_dir",
            "reference_clean_dir",
        ):
            if key in data:
                data[key] = local_path(data[key], ROOT)
        if model:
            for key in ("adapter_path", "local_base_dir"):
                model[key] = local_path(model.get(key), ROOT)
            model = ModelPaths(**model)
        if versions and model is None and "index_path" not in data:
            data["index_path"], model = versions[0].index_path, versions[0].model_paths
        return cls(
            **data,
            model_paths=model,
            gpu_approved=gpu_approved,
            search_versions=versions,
        )


def _parse_version(raw):
    if not isinstance(raw, dict) or set(raw) - {
        "name",
        "label",
        "index_path",
        "model_paths",
        "baseline",
    }:
        raise DemoError("search_versions 항목 형식 오류")
    if not isinstance(raw.get("name"), str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]{1,64}", raw["name"]
    ):
        raise DemoError("search_versions name 형식 오류")
    if type(raw.get("baseline", False)) is not bool:
        raise DemoError("baseline must be boolean")
    model = dict(raw["model_paths"])
    for key in ("adapter_path", "local_base_dir"):
        model[key] = local_path(model.get(key), ROOT)
    model = ModelPaths(**model)
    baseline = raw.get("baseline", False)
    if baseline != (model.adapter_path is None) or (model.adapter_path is None) != (
        model.adapter_sha256 is None
    ):
        raise DemoError("baseline 버전만 adapter 없이 설정할 수 있습니다.")
    return SearchVersion(
        raw["name"],
        str(raw.get("label") or raw["name"]),
        local_path(raw["index_path"], ROOT),
        model,
        baseline,
    )


@dataclass(frozen=True)
class SearchSession:
    query: str
    hits: tuple[SearchResult, ...]
    reference_hashes: tuple[str, ...]
    index_sha256: str
    status: str
    source_query: str | None = None
    version: str | None = None


@dataclass
class DemoOutput:
    result: object
    product_canvas: object
    original: Image.Image
    reference: Image.Image | None
    preview: Image.Image
    directory: Path
    image_file: Path
    metadata_file: Path
    message: str


def marked_preview(image, status):
    if status != "CPU_MOCK":
        return image.copy()
    # Add an external header so the diagnostic badge cannot damage product pixels.
    panel = Image.new("RGB", (image.width, image.height + 32), (241, 191, 80))
    panel.paste(image, (0, 32))
    ImageDraw.Draw(panel).text(
        (10, 9), "CPU MOCK - diagnostic only / NOT AI GENERATED", fill="black"
    )
    return panel


class DemoService:
    def __init__(self, config, *, retriever=retrieve_styles, backend=None, translator=None):
        self.config = config
        self._retrieve = retriever
        if translator is None and config.translation_model:
            from adstyle.demo.translate import QwenTranslator

            translator = QwenTranslator(
                config.translation_model, config.translation_revision
            )
        self._translator = translator
        self._backend = backend
        self._remover = None
        self._lock = threading.RLock()
        self._version = None
        if config.search_versions:
            self.set_version(config.search_versions[0].name)

    def versions(self):
        """(label, name) pairs for the UI; empty when one fixed model is configured."""
        return [(v.label, v.name) for v in self.config.search_versions]

    @property
    def active_version(self):
        return next(
            (v for v in self.config.search_versions if v.name == self._version), None
        )

    def set_version(self, name):
        with self._lock:
            chosen = next(
                (v for v in self.config.search_versions if v.name == name), None
            )
            if chosen is None:
                raise DemoError("알 수 없는 검색 모델 버전: " + str(name))
            if chosen.name != self._version:
                self.config = replace(
                    self.config,
                    index_path=chosen.index_path,
                    model_paths=chosen.model_paths,
                )
                self._version = chosen.name
                release_search_models()
            return chosen

    def _search_ready(self):
        c = self.config
        if c.index_path is None or c.model_paths is None:
            raise DemoError(
                "설치/데이터 미준비: CLIP 모델·adapter·gallery index를 설정하세요."
            )
        if c.model_paths.is_mock != c.mock:
            raise DemoError("CLIP mock/real 설정 불일치")
        _, _, _, meta = load_index(c.index_path, root=c.root)
        if meta["is_mock"] != c.mock:
            raise DemoError("index mock/real 불일치")
        for key in (
            "base_model_id",
            "base_model_revision",
            "processor_revision",
            "adapter_sha256",
        ):
            if meta[key] != getattr(c.model_paths, key):
                raise DemoError("CLIP index/adapter revision mismatch: " + key)
        if not c.mock:
            baseline = self.active_version is not None and self.active_version.baseline
            if not c.model_paths.local_base_dir or (
                not c.model_paths.adapter_path and not baseline
            ):
                raise DemoError("학습된 CLIP adapter 및 local base 모델 미준비")
            if not (c.model_paths.local_base_dir / "adstyle_source.json").is_file():
                raise DemoError("CLIP 모델 source manifest 미준비")
        if c.model_paths.adapter_path:
            p = c.model_paths.adapter_path
            if sha256(p / "adapter_model.safetensors") != c.model_paths.adapter_sha256:
                raise DemoError("CLIP adapter checksum mismatch")
        return meta

    def _generation_ready(self):
        c = self.config
        if c.mock:
            return
        if not c.gpu_approved:
            raise DemoError(
                "실생성 BLOCKED: 사전 GPU 승인 후 --gpu-approved가 필요합니다."
            )
        if c.sd_dir is None or not (c.sd_dir / "model_index.json").is_file():
            raise DemoError(
                "설치/데이터 미준비: 로컬 SD1.5 inpainting 가중치가 없습니다."
            )
        if not re.fullmatch("[a-f0-9]{40}", c.sd_revision or ""):
            raise DemoError("SD pinned revision 미준비")
        from adstyle.generation.sd_inpaint import compatibility_report

        report = compatibility_report()
        if report["api_status"] == "BLOCKED":
            raise DemoError("설치 미준비: " + "; ".join(report["issues"]))
        import torch

        if not torch.cuda.is_available():
            raise DemoError("NVIDIA CUDA가 없어 실생성은 BLOCKED입니다.")

    def _reference_ready(self):
        c = self.config
        if c.mock:
            return  # Separate clearly marked diagnostic wiring, never real IP success.
        self._generation_ready()
        from adstyle.generation.ip_adapter import IPAdapterConfig

        if not c.ip_dir or not c.ip_revision or not c.reference_validation:
            raise DemoError(
                "실제 IP-Adapter smoke GO 근거가 없어 reference-conditioned 비활성화"
            )
        encoder = IPAdapterConfig(c.ip_dir, c.ip_revision).validate()
        report = json.loads(c.reference_validation.read_text())
        if (
            report.get("diffusion_mode") != "REAL"
            or report.get("technical_status") != "GO"
        ):
            raise DemoError(
                "reference 검증은 REAL / GO여야 합니다. Mock은 승인 근거가 아닙니다."
            )
        for pkg in ("torch", "transformers", "diffusers"):
            if report.get("compatibility", {}).get("versions", {}).get(
                pkg
            ) != importlib.metadata.version(pkg):
                raise DemoError("reference smoke 환경 버전 불일치: " + pkg)
        for case in report.get("cases", []):
            for item in case.get("results", []):
                if (
                    item.get("condition") != "reference"
                    or item.get("status") != "REAL"
                    or item.get("technical_status") != "GO"
                ):
                    continue
                folder = local_path(item["path"], c.root)
                meta = json.loads((folder / "metadata.json").read_text())
                expected = {
                    "status": "REAL",
                    "is_mock": False,
                    "technical_status": "GO",
                    "effective_mode": "reference",
                    "fallback_reason": None,
                    "model_revision": c.sd_revision,
                    "ip_adapter_revision": c.ip_revision,
                    "local_model_index_sha256": sha256(c.sd_dir / "model_index.json"),
                    "ip_adapter_sha256": sha256(
                        c.ip_dir / "models/ip-adapter_sd15.safetensors"
                    ),
                    "image_encoder_config_sha256": sha256(encoder / "config.json"),
                }
                if (
                    all(meta.get(k) == v for k, v in expected.items())
                    and (folder / "result.png").is_file()
                ):
                    return
        raise DemoError(
            "현재 SD/IP checkpoint와 일치하는 성공한 reference smoke가 없습니다."
        )

    def readiness(self):
        result = {}
        for key, check in [
            ("search", self._search_ready),
            ("text_only", self._generation_ready),
            ("reference", self._reference_ready),
        ]:
            try:
                check()
                result[key] = {
                    "status": "CPU_MOCK" if self.config.mock else "READY_NOT_RUN",
                    "message": (
                        "MOCK 진단 경로"
                        if self.config.mock
                        else "설정 준비, 현재 세션 실행 전"
                    ),
                }
            except Exception as exc:
                result[key] = {"status": "BLOCKED", "message": str(exc)}
        result["segmentation"] = {
            "status": (
                "READY_NOT_RUN"
                if self.config.rembg_model and self.config.rembg_model.is_file()
                else "BLOCKED"
            ),
            "message": "로컬 CPU rembg 또는 업로드 alpha/수동 mask 사용; 대체 분할을 만들지 않음",
        }
        return result

    def release(self):
        with self._lock:
            release_search_models()
            if self._backend and hasattr(self._backend, "close"):
                self._backend.close()
            self._backend = None
            self._remover = None
            if self._translator is not None and hasattr(self._translator, "close"):
                self._translator.close()
            gc.collect()

    def prepare_query(self, query):
        """Return (english_query, korean_source_or_None). Korean needs a translator."""
        from adstyle.demo.translate import contains_hangul

        if (
            self._translator is None
            or not isinstance(query, str)
            or not contains_hangul(query)
        ):
            return validate_query(query), None
        source = query.strip()
        if len(source) > 1000:
            raise DemoError("스타일 문장이 너무 깁니다.")
        try:
            english = self._translator.translate(source)
        except Exception as exc:
            raise DemoError(f"한국어 번역 실패: {exc}") from exc
        return validate_query(english), source

    def search(self, query):
        query, source = self.prepare_query(query)
        with self._lock:
            try:
                meta = self._search_ready()
                if self._backend and hasattr(self._backend, "close"):
                    self._backend.close()
                hits = tuple(
                    self._retrieve(
                        query, 5, self.config.index_path, self.config.model_paths
                    )
                )
                if not hits:
                    raise DemoError("gallery 검색 결과가 없습니다.")
                for hit in hits:
                    path = Path(hit.image_path).resolve()
                    if (
                        not path.is_relative_to(self.config.root.resolve())
                        or not path.is_file()
                    ):
                        raise DemoError("검색 결과 파일이 없습니다/안전하지 않습니다.")
                return SearchSession(
                    query,
                    hits,
                    tuple(sha256(h.image_path) for h in hits),
                    sha256(self.config.index_path / "index_meta.json"),
                    "CPU_MOCK" if meta["is_mock"] else "REAL",
                    source,
                    self._version,
                )
            except Exception as exc:
                raise DemoError(str(exc)) from exc

    def select(self, session, selected=0):
        if (
            not isinstance(session, SearchSession)
            or type(selected) is not int
            or not 0 <= selected < len(session.hits)
        ):
            raise DemoError("검색 후 Top-5 중 한 장을 선택하세요.")
        if session.version != self._version:
            raise DemoError("검색 모델 버전이 바뀌었습니다. 다시 검색하세요.")
        hit = session.hits[selected]
        if sha256(self.config.index_path / "index_meta.json") != session.index_sha256:
            raise DemoError("index가 변경되었습니다. 다시 검색하세요.")
        # Resolve selection only against the trusted index, never a path supplied by a widget.
        _, _, rows, _ = load_index(self.config.index_path, root=self.config.root)
        allowed = {
            r["image_id"]: (self.config.root / r["image_path"]).resolve() for r in rows
        }
        if (
            allowed.get(hit.image_id) != Path(hit.image_path).resolve()
            or sha256(hit.image_path) != session.reference_hashes[selected]
        ):
            raise DemoError("참조 파일이 변경/누락되었습니다. 다시 검색하세요.")
        return load_upload(hit.image_path, [self.config.root]).convert("RGB")

    def reference_preview(self, session, selected=0):
        """UI-only enlargement; generation always reopens the original indexed file."""
        return ImageOps.contain(self.select(session, selected), (512, 512))

    def _clean_reference(self, hit, file_sha256, reference, method, options):
        """A1: product-erased reference (cache first). Returns (image, mask, metadata)."""
        config = CleanConfig(method=method)
        cache = ReferenceCleanCache(
            local_path(self.config.reference_clean_dir, self.config.root), config
        )
        result = cache.get(hit.image_id, file_sha256)
        if result is None:
            if self._remover is None:
                raise DemoError("참조 정리에는 로컬 rembg 모델이 필요합니다.")
            result = clean_reference(
                reference,
                remover=self._remover,
                config=config,
                backend=self._backend if method == "sd" else None,
                device=options.device,
                dtype=options.dtype,
            )
            # Mock output is a diagnostic pattern; never store it as a real cleaned reference.
            if not (method == "sd" and self._backend.is_mock):
                cache.put(hit.image_id, file_sha256, result)
            result.metadata["cache_hit"] = False
        image = result.image if result.image is not None else reference
        return image, result.mask, {**result.metadata, "applied": result.image is not None}

    def generate(
        self,
        product,
        query,
        session=None,
        selected=0,
        *,
        canvas=None,
        options=None,
        user_mask=None,
        reference_cleaning=None,
    ):
        query, _ = self.prepare_query(query)
        if reference_cleaning in (None, "off"):
            reference_cleaning = None
        elif reference_cleaning not in ("sd", "blur", "crop"):
            raise DemoError("reference_cleaning은 off, sd, blur, crop 중 하나여야 합니다.")
        options = options or GenerationOptions()
        canvas = canvas or CanvasConfig()
        with self._lock:
            self._generation_ready()
            options.validate()
            if options.mode == "reference":
                self._reference_ready()
                if session is None or session.query != query:
                    raise DemoError(
                        "현재 스타일 문장으로 다시 검색하고 참조를 선택하세요."
                    )
                reference = self.select(session, selected)
            else:
                reference = None
            if not isinstance(product, Image.Image):
                raise DemoError("제품 이미지를 업로드하세요.")
            try:
                if (
                    self._remover is None
                    and self.config.rembg_model is not None
                    and self.config.rembg_model.is_file()
                ):
                    self._remover = LocalRembg(self.config.rembg_model)
                prepared = prepare_product(
                    product, canvas, user_mask=user_mask, remover=self._remover
                )
                release_search_models()  # Free CPU CLIP before SD; CLIP never uses the GPU here.
                options = replace(
                    options,
                    device="cpu" if self.config.mock else "cuda",
                    dtype="float32" if self.config.mock else "float16",
                )
                if self._backend is None:
                    if self.config.mock:
                        self._backend = MockDiffusionBackend()
                    else:
                        from adstyle.generation.sd_inpaint import SDInpaintBackend
                        from adstyle.generation.ip_adapter import IPAdapterConfig

                        ip = (
                            IPAdapterConfig(self.config.ip_dir, self.config.ip_revision)
                            if self.config.ip_dir
                            else None
                        )
                        self._backend = SDInpaintBackend(
                            self.config.sd_dir,
                            revision=self.config.sd_revision,
                            allow_real=self.config.gpu_approved,
                            ip_config=ip,
                        )
                if self._backend.is_mock != self.config.mock:
                    raise DemoError("backend mock/real 설정 불일치")
                original_reference, clean_mask, cleaning = reference, None, None
                if reference is not None and reference_cleaning:
                    reference, clean_mask, cleaning = self._clean_reference(
                        session.hits[selected],
                        session.reference_hashes[selected],
                        reference,
                        reference_cleaning,
                        options,
                    )
                result = generate_ad(
                    prepared, reference, query, options, backend=self._backend
                )
                run_id = (
                    "CPU_MOCK-" if self.config.mock else "REAL-"
                ) + uuid.uuid4().hex
                destination = (
                    local_path(self.config.output_dir, self.config.root) / run_id
                )
                result.metadata.update(
                    run_id=run_id,
                    started_at=datetime.now(timezone.utc).isoformat(),
                    workflow_status=result.status,
                    segmentation_status=(
                        "REAL"
                        if prepared.alpha_source == "rembg"
                        else "CPU_IMAGE_PROCESSING"
                    ),
                    input_pixels_sha256=image_digest(product),
                    search_status=session.status if session else "NOT_RUN",
                    search_index_sha256=session.index_sha256 if session else None,
                    selected_image_id=(
                        session.hits[selected].image_id if reference else None
                    ),
                    reference_file_sha256=(
                        session.reference_hashes[selected] if reference else None
                    ),
                    reference_file_path=(
                        str(
                            session.hits[selected].image_path.relative_to(
                                self.config.root
                            )
                        )
                        if reference
                        else None
                    ),
                    experiment_group=(
                        "fallback_" if result.metadata.get("fallback_reason") else ""
                    )
                    + result.metadata["effective_mode"],
                    reference_cleaning=cleaning,
                    config_sha256=object_hash(
                        {
                            "canvas": asdict(canvas),
                            "generation": asdict(options),
                            "reference_cleaning": (
                                cleaning["config_key"] if cleaning else None
                            ),
                        }
                    ),
                    code_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                    ).strip(),
                    code_dirty=bool(
                        subprocess.check_output(
                            ["git", "status", "--porcelain"], cwd=ROOT
                        )
                    ),
                    content_leakage_risk="Reference product/text may leak; human review required.",
                    pixel_preservation_scope="opaque placed foreground, after resize; not original resolution",
                )
                save_result(result, prepared, destination)
                product.save(destination / "original.png")
                if original_reference is not None:
                    original_reference.save(destination / "selected_reference.png")
                if cleaning and cleaning["applied"]:
                    reference.save(destination / "cleaned_reference.png")
                if clean_mask is not None:
                    clean_mask.save(destination / "reference_clean_mask.png")
                if result.image is None:
                    raise DemoError(
                        f"{result.status}: {result.metadata.get('error')} (진단: {destination/'metadata.json'})"
                    )
                preview = marked_preview(result.image, result.status)
                image_file = destination / (
                    "CPU_MOCK_preview.png"
                    if result.status == "CPU_MOCK"
                    else "result.png"
                )
                preview.save(image_file)
                message = f"{result.status} · {result.metadata['effective_mode']} · 제품 내부 픽셀 차이 {result.metadata['opaque_product_max_abs_diff']}"
                if result.metadata.get("fallback_reason"):
                    message += (
                        " · 명시적 TEXT-ONLY FALLBACK: "
                        + result.metadata["fallback_reason"]
                    )
                if result.status == "CPU_MOCK":
                    message += " · AI 생성/스타일 품질 검증 결과가 아닙니다."
                return DemoOutput(
                    result,
                    prepared,
                    product.copy(),
                    reference,
                    preview,
                    destination,
                    image_file,
                    destination / "metadata.json",
                    message,
                )
            except (GenerationError, OSError, ValueError, ImportError) as exc:
                raise DemoError(str(exc)) from exc
