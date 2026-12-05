"""Local Gradio workflow. UI calls service functions; it never imports a trainer."""

import argparse
import atexit
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_TEMP_DIR", str(ROOT / ".cache/gradio-demo"))
from adstyle.demo.service import DemoConfig, DemoService, DemoError, load_upload
from adstyle.generation.types import CanvasConfig, GenerationOptions


def create_app(service):
    import gradio as gr

    state = service.readiness()
    mock = service.config.mock
    choices = [
        ("MOCK text-only diagnostic" if mock else "Text-only baseline", "text_only")
    ]
    if state["reference"]["status"] != "BLOCKED":
        choices.append(
            (
                (
                    "MOCK reference wiring — not real IP-Adapter"
                    if mock
                    else "Reference-conditioned · verified SD/IP"
                ),
                "reference",
            )
        )
    with gr.Blocks(
        title="AdStyle · Local studio",
        analytics_enabled=False,
        delete_cache=(3600, 86400),
    ) as app:
        gr.Markdown(
            "# AdStyle · Local studio\n제품 사진과 스타일 문장으로 광고 배경을 탐색합니다."
        )
        gr.Markdown(
            (
                "### 🟠 CPU MOCK · 진단 시연 / AI 생성 결과 아님"
                if mock
                else "### Local models · 준비 상태를 확인하세요"
            ),
            elem_id="mode_badge",
        )
        gr.Markdown(
            "**참조 제품/문구가 결과에 복사될 수 있습니다.** 제품 픽셀 보존과 자연스러운 접촉 그림자·조명 일치는 별도 검토 대상입니다."
        )
        with gr.Accordion("기능별 준비 상태 / 모델·데이터 안내", open=not mock):
            gr.JSON(value=state, label="REAL 실행 전 준비 상태", elem_id="readiness")
        session = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(
                    label="1 · 제품 사진 업로드 (PNG / JPEG / WebP, ≤20 MB)",
                    file_types=[".png", ".jpg", ".jpeg", ".webp"],
                    type="filepath",
                    elem_id="product_upload",
                )
                original = gr.Image(
                    buttons=["fullscreen"],
                    label="원본 제품",
                    interactive=False,
                    type="pil",
                    format="png",
                    image_mode="RGBA",
                    height=250,
                )
                with gr.Accordion("선택 사항 · 직접 만든 제품 마스크", open=False):
                    mask = gr.File(
                        label="흰색=제품 · 원본과 동일 크기 · rembg 실패 시 사용",
                        file_types=[".png"],
                        type="filepath",
                    )
                version = gr.Dropdown(
                    label="검색 모델 버전 · 같은 문장으로 학습 버전별 결과 비교",
                    choices=service.versions(),
                    value=(
                        service.active_version.name if service.active_version else None
                    ),
                    visible=len(service.versions()) > 1,
                    interactive=True,
                    elem_id="search_version",
                )
                query = gr.Textbox(
                    label=(
                        "2 · Style description (English, 한국어는 자동 번역)"
                        if service.config.translation_model
                        else "2 · Style description (English only)"
                    ),
                    placeholder="Warm studio light, pale stone, minimal composition",
                    lines=2,
                    elem_id="style_query",
                )
                search_button = gr.Button(
                    "Search Top-5 · 검색만 실행",
                    variant="primary",
                    elem_id="search_button",
                )
            with gr.Column(scale=2):
                gallery = gr.Gallery(
                    buttons=["fullscreen"],
                    label="Top-5 · cosine similarity (확률/품질 점수 아님)",
                    columns=5,
                    rows=1,
                    height=250,
                    interactive=False,
                    format="png",
                    elem_id="search_gallery",
                )
                select = gr.Dropdown(
                    label="3 · 참조 선택 (기본 Top-1)",
                    choices=[],
                    interactive=True,
                    elem_id="reference_select",
                )
                reference = gr.Image(
                    buttons=["fullscreen"],
                    label="선택한 실제 참조 파일 · MOCK 모드에서는 합성 fixture",
                    interactive=False,
                    type="pil",
                    format="png",
                    height=250,
                )
        status = gr.Textbox(
            value="제품 사진을 업로드하고 영어 스타일 문장으로 검색하세요.",
            label="진행 상태",
            interactive=False,
            elem_id="workflow_status",
        )
        with gr.Row():
            mode = gr.Radio(
                choices=choices,
                value="text_only",
                label="4 · 생성 방식",
                elem_id="generation_mode",
            )
            fallback = gr.Checkbox(
                value=False,
                label="참조 생성 실패 시 text-only 재시도 허용 (다른 실험군으로 기록)",
            )
        if state["reference"]["status"] == "BLOCKED":
            gr.Markdown(
                "Reference-conditioned 비활성화: " + state["reference"]["message"]
            )
        with gr.Accordion("생성 옵션", open=True):
            with gr.Row():
                steps = gr.Slider(1, 50, value=20, step=1, label="Steps")
                seed = gr.Number(value=42, precision=0, label="Seed")
                adapter = gr.Slider(
                    0, 1, value=0.6, step=0.05, label="IP-Adapter scale"
                )
            with gr.Row():
                scale = gr.Slider(0.2, 0.8, value=0.65, step=0.05, label="제품 크기")
                center_x = gr.Slider(
                    0.25, 0.75, value=0.5, step=0.05, label="가로 위치"
                )
                center_y = gr.Slider(
                    0.25, 0.75, value=0.5, step=0.05, label="세로 위치"
                )
            gr.Markdown(
                "제품이 캔버스 밖으로 나가면 자르지 않고 위치/크기 수정을 안내합니다."
            )
        generate_button = gr.Button(
            "Generate · 배경 생성 및 원본 제품 합성",
            variant="primary",
            interactive=state["text_only"]["status"] != "BLOCKED",
            elem_id="generate_button",
        )
        with gr.Row():
            foreground = gr.Image(
                buttons=["fullscreen"],
                label="추출·배치한 제품",
                interactive=False,
                image_mode="RGBA",
                format="png",
                height=280,
            )
            keep = gr.Image(
                buttons=["fullscreen"],
                label="보존 마스크 · 흰색=제품",
                interactive=False,
                image_mode="L",
                format="png",
                height=280,
            )
            repaint = gr.Image(
                buttons=["fullscreen"],
                label="SD 마스크 · 흰색=재생성",
                interactive=False,
                image_mode="L",
                format="png",
                height=280,
            )
            result = gr.Image(
                buttons=["fullscreen"],
                label="결과 · MOCK이면 진단 배너 포함",
                interactive=False,
                format="png",
                height=280,
                elem_id="result_preview",
            )
        with gr.Row():
            image_file = gr.File(
                label="결과 PNG 저장",
                interactive=False,
                height=80,
                elem_id="image_download",
            )
            metadata_file = gr.File(
                label="메타데이터 JSON 저장",
                height=80,
                interactive=False,
                elem_id="metadata_download",
            )
        with gr.Accordion("실행 메타데이터", open=False):
            metadata = gr.JSON(label="status / provenance / effective mode")
        release = gr.Button("로드된 모델 메모리 해제")
        generated_outputs = [
            foreground,
            keep,
            repaint,
            result,
            image_file,
            metadata_file,
            metadata,
        ]

        def product_changed(path):
            try:
                im = load_upload(path, [service.config.upload_dir])
                return [
                    im,
                    "제품 업로드 완료. RGB 사진은 rembg 또는 직접 만든 mask가 필요합니다.",
                    *[None] * 7,
                ]
            except Exception as exc:
                return [None, "입력 오류: " + str(exc), *[None] * 7]

        def do_search(text):
            try:
                current = service.search(text)
                pictures = [
                    (
                        service.reference_preview(current, i),
                        f"#{h.rank} · {h.score:.4f}",
                    )
                    for i, h in enumerate(current.hits)
                ]
                choices = [
                    (f"Top {h.rank} · {h.score:.4f} · {h.image_id}", str(i))
                    for i, h in enumerate(current.hits)
                ]
                return [
                    current,
                    pictures,
                    gr.Dropdown(choices=choices, value="0"),
                    pictures[0][0],
                    current.status
                    + (
                        f" · 번역: {current.source_query} → {current.query}"
                        if current.source_query
                        else ""
                    )
                    + (
                        f" · 모델: {service.active_version.label}"
                        if service.active_version
                        else ""
                    )
                    + " · 검색 완료. SD 생성은 실행하지 않았습니다.",
                    *[None] * 7,
                ]
            except Exception as exc:
                return [
                    None,
                    [],
                    gr.Dropdown(choices=[], value=None),
                    None,
                    "검색 실패 / 설치·데이터 확인: " + str(exc),
                    *[None] * 7,
                ]

        def choose(current, value):
            try:
                return (
                    service.reference_preview(current, int(value or 0)),
                    "참조 선택 완료. Generate 버튼으로 별도 실행하세요.",
                    *[None] * 7,
                )
            except Exception as exc:
                return None, "참조 선택 오류: " + str(exc), *[None] * 7

        def do_generate(
            path,
            mask_path,
            text,
            current,
            selection,
            mode_value,
            step_count,
            seed_value,
            adapter_value,
            size,
            x,
            y,
            allow_fallback,
        ):
            try:
                product = load_upload(path, [service.config.upload_dir])
                user_mask = (
                    load_upload(mask_path, [service.config.upload_dir]).convert("L")
                    if mask_path
                    else None
                )
                if int(seed_value) != seed_value:
                    raise DemoError("seed는 정수여야 합니다.")
                output = service.generate(
                    product,
                    text,
                    current,
                    int(selection or 0),
                    canvas=CanvasConfig(product_scale=size, center_xy=(x, y)),
                    options=GenerationOptions(
                        mode=mode_value,
                        steps=int(step_count),
                        seed=int(seed_value),
                        adapter_scale=adapter_value,
                        explicit_fallback=allow_fallback,
                    ),
                    user_mask=user_mask,
                )
                pc = output.product_canvas
                return [
                    output.message,
                    pc.foreground_rgba,
                    pc.keep_mask,
                    pc.repaint_mask,
                    output.preview,
                    str(output.image_file),
                    str(output.metadata_file),
                    {**output.result.metadata, "status": output.result.status},
                ]
            except Exception as exc:
                return ["생성 실패 / 설정·데이터 확인: " + str(exc), *[None] * 7]

        upload.change(
            product_changed,
            upload,
            [original, status, *generated_outputs],
            api_name="preview_product",
        )
        query.input(
            lambda: [
                None,
                [],
                gr.Dropdown(choices=[], value=None),
                None,
                "스타일 변경: 다시 검색하세요.",
                *[None] * 7,
            ],
            None,
            [session, gallery, select, reference, status, *generated_outputs],
            api_name=False,
        )
        def change_version(name):
            try:
                chosen = service.set_version(name)
                message = f"검색 모델 변경: {chosen.label} · 다시 검색하세요."
            except Exception as exc:
                message = "검색 모델 변경 실패: " + str(exc)
            return [
                None,
                [],
                gr.Dropdown(choices=[], value=None),
                None,
                message,
                *[None] * 7,
            ]

        version.change(
            change_version,
            version,
            [session, gallery, select, reference, status, *generated_outputs],
            api_name=False,
            concurrency_id="models",
            concurrency_limit=1,
        )
        search_button.click(
            do_search,
            query,
            [session, gallery, select, reference, status, *generated_outputs],
            api_name="search",
            concurrency_id="models",
            concurrency_limit=1,
        )
        select.input(
            choose,
            [session, select],
            [reference, status, *generated_outputs],
            api_name="select_reference",
            concurrency_id="models",
            concurrency_limit=1,
        )
        generate_button.click(
            do_generate,
            [
                upload,
                mask,
                query,
                session,
                select,
                mode,
                steps,
                seed,
                adapter,
                scale,
                center_x,
                center_y,
                fallback,
            ],
            [status, *generated_outputs],
            api_name="generate",
            concurrency_id="models",
            concurrency_limit=1,
        )

        def options_changed():
            return [
                "생성 옵션/마스크 변경: Generate를 눌러 다시 생성하세요.",
                *[None] * 7,
            ]

        for control in (
            mode,
            steps,
            seed,
            adapter,
            scale,
            center_x,
            center_y,
            fallback,
        ):
            control.input(
                options_changed, None, [status, *generated_outputs], api_name=False
            )
        mask.change(options_changed, None, [status, *generated_outputs], api_name=False)

        def free():
            service.release()
            return "모델 메모리 해제 완료. 다음 요청에서 필요한 모델만 로드합니다."

        release.click(
            free,
            None,
            status,
            api_name="release",
            concurrency_id="models",
            concurrency_limit=1,
        )
    app.queue(default_concurrency_limit=1, max_size=8, api_open=False)
    return app


def launch_app(service, *, port=7860, prevent_thread_lock=False):
    import gradio as gr

    config = service.config
    config.upload_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(service)
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        inbrowser=False,
        show_error=False,
        prevent_thread_lock=prevent_thread_lock,
        max_file_size="20mb",
        allowed_paths=[str(config.output_dir)],
        blocked_paths=[
            str(ROOT / ".git"),
            str(ROOT / "checkpoints"),
            str(ROOT / ".venv"),
        ],
        theme=gr.themes.Soft(font=["system-ui", "sans-serif"], font_mono=["monospace"]),
        footer_links=[],
        strict_cors=True,
    )
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Explicitly marked CPU fixture mode; never trains",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/demo.json")
    parser.add_argument(
        "--gpu-approved",
        action="store_true",
        help="Records prior explicit approval for real GPU generation",
    )
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.mock:
        from adstyle.demo.fixtures import mock_config

        config = mock_config()
    else:
        config = DemoConfig.from_file(args.config, gpu_approved=args.gpu_approved)
    os.environ["GRADIO_TEMP_DIR"] = str(config.upload_dir)
    service = DemoService(config)
    atexit.register(service.release)
    launch_app(service, port=args.port)


if __name__ == "__main__":
    main()
