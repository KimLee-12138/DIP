from __future__ import annotations

import base64
import html
import tempfile
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, UnidentifiedImageError

from predict_single import predict_image


PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "evaluation_fused_linear.txt"
CONFUSION_MATRIX_PATH = (
    PROJECT_ROOT / "outputs" / "figures" / "confusion_matrix_fused_linear.png"
)


def image_array_to_display_rgb(array: np.ndarray, cmap: str | None = None) -> np.ndarray:
    arr = np.asarray(array)

    if arr.ndim == 2:
        arr = arr.astype(np.float32)
        min_value = float(np.min(arr))
        max_value = float(np.max(arr))
        if np.isclose(min_value, max_value):
            normalized = np.zeros_like(arr, dtype=np.float32)
        else:
            normalized = (arr - min_value) / (max_value - min_value)

        if cmap is None:
            rgb = (normalized * 255).clip(0, 255).astype(np.uint8)
            rgb = np.stack([rgb] * 3, axis=-1)
        else:
            rgba = plt.get_cmap(cmap)(normalized)
            rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    elif arr.ndim == 3:
        rgb = arr[:, :, :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported image array shape: {arr.shape}")

    return rgb


def image_array_to_base64(array: np.ndarray, cmap: str | None = None) -> str:
    rgb = image_array_to_display_rgb(array, cmap=cmap)
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def pil_image_to_base64(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def inject_global_css(mode: str) -> None:
    is_workspace = mode == "workspace"
    app_background = (
        """
        radial-gradient(circle at 15% 8%, rgba(0, 102, 204, 0.08), transparent 25%),
        radial-gradient(circle at 92% 2%, rgba(120, 120, 128, 0.10), transparent 30%),
        linear-gradient(180deg, #f5f5f7 0%, #ffffff 44%, #f5f5f7 100%)
        """
        if is_workspace
        else """
        radial-gradient(circle at 18% 12%, rgba(0, 113, 227, 0.28), transparent 30%),
        radial-gradient(circle at 88% 8%, rgba(139, 92, 246, 0.22), transparent 28%),
        radial-gradient(circle at 52% 88%, rgba(45, 212, 191, 0.10), transparent 34%),
        linear-gradient(180deg, #050816 0%, #0b1020 48%, #050816 100%)
        """
    )
    text_color = "#1d1d1f" if is_workspace else "#f8fafc"
    muted_color = "#86868b" if is_workspace else "#a8b3cf"
    card_bg = "#ffffff" if is_workspace else "rgba(255,255,255,0.075)"
    card_border = "rgba(0,0,0,0.04)" if is_workspace else "rgba(255,255,255,0.14)"
    shadow = (
        "0 10px 40px -10px rgba(0,0,0,0.08)"
        if is_workspace
        else "0 28px 90px rgba(0, 0, 0, 0.34)"
    )

    st.markdown(
        f"""
        <style>
        :root {{
            --app-text: {text_color};
            --app-muted: {muted_color};
            --app-card: {card_bg};
            --app-border: {card_border};
            --app-shadow: {shadow};
            --apple-blue: #0066cc;
            --apple-bg: #f5f5f7;
            --apple-text: #1d1d1f;
            --apple-muted: #86868b;
            --green: #2e7d32;
            --red: #c62828;
            --font-stack: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}

        html, body, [class*="css"] {{
            font-family: var(--font-stack);
        }}

        .stApp {{
            background: {app_background};
            color: var(--app-text);
        }}

        .stApp::before {{
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            opacity: {"0.05" if is_workspace else "0.18"};
            background-image:
                linear-gradient(rgba(255,255,255,0.045) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255,255,255,0.045) 1px, transparent 1px);
            background-size: 72px 72px;
            mask-image: linear-gradient(to bottom, black, transparent 78%);
        }}

        #MainMenu, footer, header[data-testid="stHeader"] {{
            visibility: hidden;
        }}

        .block-container {{
            max-width: 1220px;
            padding-top: {"2.1rem" if is_workspace else "1.2rem"};
            padding-bottom: 4rem;
            position: relative;
            z-index: 1;
        }}

        h1, h2, h3, p {{
            letter-spacing: 0;
        }}

        .section-head {{
            margin: 3.1rem 0 1.25rem;
        }}

        .section-kicker {{
            color: var(--apple-blue);
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin-bottom: 0.62rem;
        }}

        .section-title {{
            color: var(--app-text);
            font-size: clamp(2rem, 4vw, 3.35rem);
            font-weight: 850;
            line-height: 1.04;
            margin: 0 0 0.58rem;
        }}

        .section-copy {{
            max-width: 780px;
            color: var(--app-muted);
            font-size: 1rem;
            line-height: 1.75;
            margin: 0;
        }}

        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin: 2rem 0 0;
        }}

        .metric-card {{
            min-height: 128px;
            border-radius: 26px;
            padding: 1.2rem;
            border: 1px solid {"rgba(255,255,255,0.14)" if not is_workspace else "var(--app-border)"};
            background: {"rgba(255,255,255,0.075)" if not is_workspace else "#ffffff"};
            box-shadow: {"0 28px 90px rgba(0,0,0,0.34)" if not is_workspace else "var(--app-shadow)"};
            backdrop-filter: blur(22px);
            -webkit-backdrop-filter: blur(22px);
            transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
            animation: riseIn 620ms ease both;
        }}

        .metric-card:hover {{
            transform: translateY(-5px);
            box-shadow: {"0 34px 105px rgba(0,0,0,0.45)" if not is_workspace else "0 16px 48px -14px rgba(0,0,0,0.16)"};
        }}

        .metric-card:nth-child(2) {{ animation-delay: 90ms; }}
        .metric-card:nth-child(3) {{ animation-delay: 180ms; }}
        .metric-card:nth-child(4) {{ animation-delay: 270ms; }}

        .metric-label {{
            color: var(--app-muted);
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 1.05rem;
        }}

        .metric-value {{
            color: var(--app-text);
            font-size: clamp(1.25rem, 2vw, 1.72rem);
            font-weight: 850;
            line-height: 1.12;
        }}

        .metric-note {{
            color: var(--app-muted);
            font-size: 0.88rem;
            margin-top: 0.5rem;
        }}

        .stButton > button {{
            border: 0;
            border-radius: 999px;
            padding: 0.76rem 1.55rem;
            color: {"#050816" if not is_workspace else "#1d1d1f"};
            background: {"linear-gradient(135deg, #ffffff, #dbeafe)" if not is_workspace else "#f5f5f7"};
            box-shadow: {"0 0 38px rgba(147,197,253,0.32)" if not is_workspace else "inset 0 0 0 1px rgba(0,0,0,0.04)"};
            font-weight: 800;
            transition: transform 160ms ease, box-shadow 160ms ease, background 160ms ease;
        }}

        .stButton > button:hover {{
            transform: translateY(-2px) scale(1.01);
            background: {"linear-gradient(135deg, #ffffff, #dbeafe)" if not is_workspace else "#e8e8ed"};
            box-shadow: {"0 0 54px rgba(147,197,253,0.44)" if not is_workspace else "inset 0 0 0 1px rgba(0,0,0,0.06), 0 8px 24px -16px rgba(0,0,0,0.22)"};
        }}

        .ws-header-grid {{
            display: grid;
            grid-template-columns: minmax(0, 1fr) auto;
            gap: 1.5rem;
            align-items: center;
            margin-bottom: 2.1rem;
        }}

        .ws-kicker {{
            color: var(--apple-blue);
            font-size: 0.75rem;
            font-weight: 850;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.62rem;
        }}

        .workspace-title {{
            color: #1d1d1f;
            font-size: clamp(2.25rem, 4.6vw, 4.15rem);
            font-weight: 880;
            letter-spacing: -0.05em;
            line-height: 1.02;
            margin-bottom: 0.72rem;
        }}

        .workspace-subtitle {{
            max-width: 790px;
            color: #86868b;
            font-size: 1.04rem;
            line-height: 1.72;
        }}

        .ws-card, .upload-station, .preview-card, .prediction-card,
        .empty-card, .eval-pill {{
            background: #ffffff;
            border-radius: 24px;
            border: 1px solid rgba(0,0,0,0.04);
            box-shadow: 0 10px 40px -10px rgba(0,0,0,0.08);
            transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
        }}

        .ws-card:hover, .upload-station:hover, .preview-card:hover,
        .prediction-card:hover, .empty-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 18px 54px -20px rgba(0,0,0,0.16);
            border-color: rgba(0,102,204,0.14);
        }}

        .upload-station, .prediction-card, .empty-card {{
            min-height: 452px;
            padding: 32px;
        }}

        .panel-title {{
            color: #1d1d1f;
            font-size: 1.46rem;
            font-weight: 820;
            letter-spacing: -0.02em;
            margin-bottom: 0.42rem;
        }}

        .panel-copy {{
            color: #86868b;
            font-size: 0.98rem;
            line-height: 1.68;
            margin: 0 0 1.45rem;
        }}

        div[data-testid="stFileUploader"] {{
            margin: -270px 32px 0;
            border: 0 !important;
            background: transparent !important;
            box-shadow: none !important;
            padding: 0 !important;
        }}

        [data-testid="stFileUploader"] section {{
            border: 0 !important;
            background: transparent !important;
            padding: 0 !important;
        }}

        [data-testid="stFileUploaderDropzone"] {{
            min-height: 208px;
            border: 2px dashed #d2d2d7 !important;
            border-radius: 24px !important;
            background:
                radial-gradient(circle at 50% 0%, rgba(0,102,204,0.08), transparent 42%),
                #fbfbfd !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.9);
            transition: transform 180ms ease, border-color 180ms ease, background 180ms ease, box-shadow 180ms ease;
        }}

        [data-testid="stFileUploaderDropzone"]:hover {{
            transform: translateY(-2px);
            border-color: #0066cc !important;
            background:
                radial-gradient(circle at 50% 0%, rgba(0,102,204,0.14), transparent 46%),
                #f5f7fb !important;
            box-shadow: 0 16px 36px -26px rgba(0,102,204,0.55);
        }}

        [data-testid="stFileUploaderDropzoneInstructions"] {{
            color: #86868b !important;
            font-size: 0.96rem !important;
            line-height: 1.5 !important;
        }}

        [data-testid="stFileUploaderDropzoneInstructions"] span,
        [data-testid="stFileUploaderDropzoneInstructions"] small,
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] p,
        [data-testid="stFileUploader"] span {{
            color: #86868b !important;
        }}

        [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stFileUploader"] button {{
            border: 0 !important;
            border-radius: 999px !important;
            color: #ffffff !important;
            background: #0066cc !important;
            padding: 0.58rem 1.1rem !important;
            font-weight: 800 !important;
            box-shadow: 0 10px 24px -14px rgba(0,102,204,0.72) !important;
            transition: transform 160ms ease, background 160ms ease, box-shadow 160ms ease !important;
        }}

        [data-testid="stFileUploaderDropzone"] button:hover,
        [data-testid="stFileUploader"] button:hover {{
            transform: translateY(-1px);
            background: #0077ed !important;
            box-shadow: 0 14px 28px -16px rgba(0,102,204,0.85) !important;
        }}

        .preview-card {{
            margin-top: 1.15rem;
            padding: 18px;
            animation: scaleFade 300ms ease both;
        }}

        .preview-card img {{
            width: 100%;
            display: block;
            border-radius: 18px;
            object-fit: contain;
            background: #f5f5f7;
        }}

        .preview-card img {{
            max-height: 260px;
        }}

        .preview-meta-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            padding-top: 0.85rem;
            color: #86868b;
            font-size: 0.88rem;
        }}

        .success-pill {{
            flex-shrink: 0;
            color: #2e7d32;
            background: #e8f5e9;
            border-radius: 999px;
            padding: 0.32rem 0.68rem;
            font-size: 0.78rem;
            font-weight: 800;
        }}

        .empty-card {{
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            overflow: hidden;
        }}

        .empty-icon {{
            width: 76px;
            height: 76px;
            margin: 0 auto 1.15rem;
            border-radius: 28px;
            display: grid;
            place-items: center;
            color: #86868b;
            background: #f5f5f7;
            box-shadow: inset 0 0 0 1px rgba(0,0,0,0.04);
            font-size: 1.45rem;
            font-weight: 850;
        }}

        .empty-title {{
            color: #1d1d1f;
            font-size: 1.55rem;
            font-weight: 850;
            letter-spacing: -0.02em;
            margin-bottom: 0.55rem;
        }}

        .empty-copy {{
            max-width: 380px;
            color: #86868b;
            line-height: 1.7;
            margin: 0 auto 1.2rem;
        }}

        .placeholder-row {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.62rem;
            max-width: 420px;
            margin: 0 auto;
        }}

        .placeholder-chip {{
            color: #86868b;
            background: #f5f5f7;
            border-radius: 14px;
            padding: 0.72rem 0.55rem;
            font-size: 0.78rem;
            font-weight: 760;
        }}

        .prediction-card {{
            padding: 32px;
            animation: scaleFade 320ms ease both;
            overflow: hidden;
        }}

        .result-badge {{
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.48rem 0.98rem;
            font-size: 0.84rem;
            font-weight: 900;
            letter-spacing: 0.045em;
            text-transform: uppercase;
            margin-bottom: 1.15rem;
        }}

        .badge-real {{
            color: #2e7d32;
            background: #e8f5e9;
            border: 1px solid rgba(46,125,50,0.12);
            box-shadow: 0 0 32px rgba(46,125,50,0.12);
        }}

        .badge-fake {{
            color: #c62828;
            background: #ffebee;
            border: 1px solid rgba(198,40,40,0.12);
            box-shadow: 0 0 32px rgba(198,40,40,0.12);
        }}

        .result-label {{
            color: #1d1d1f;
            font-size: clamp(3.2rem, 7.5vw, 5.2rem);
            font-weight: 920;
            letter-spacing: 0;
            line-height: 0.92;
            margin-bottom: 0.7rem;
        }}

        .result-zh {{
            color: #86868b;
            font-size: 1.02rem;
            margin-bottom: 1.1rem;
        }}

        .score-box {{
            border-radius: 22px;
            padding: 1rem;
            background: #f5f5f7;
            border: 1px solid rgba(0,0,0,0.04);
            margin-bottom: 1rem;
        }}

        .score-label {{
            color: #86868b;
            font-size: 0.76rem;
            font-weight: 850;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}

        .score-value {{
            display: inline-block;
            color: transparent;
            background: linear-gradient(135deg, #1d1d1f, #0066cc 55%, #7c3aed);
            -webkit-background-clip: text;
            background-clip: text;
            font-size: 2rem;
            font-weight: 920;
            line-height: 1.12;
            margin: 0.12rem 0 0.35rem;
        }}

        .score-help {{
            color: #86868b;
            font-size: 0.88rem;
            line-height: 1.55;
        }}

        .feature-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.72rem;
        }}

        .feature-chip {{
            border-radius: 18px;
            padding: 0.88rem;
            background: #fbfbfd;
            border: 1px solid rgba(0,0,0,0.04);
        }}

        .feature-chip span {{
            display: block;
            color: #86868b;
            font-size: 0.72rem;
            font-weight: 850;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.18rem;
        }}

        .feature-chip strong {{
            color: #1d1d1f;
            font-size: 1.32rem;
            font-weight: 870;
        }}

        div[data-testid="stExpander"] {{
            border: 1px solid rgba(0,0,0,0.04);
            border-radius: 24px;
            background: #ffffff;
            box-shadow: 0 10px 40px -10px rgba(0,0,0,0.08);
            overflow: hidden;
        }}

        div[data-testid="stExpander"] summary {{
            color: #1d1d1f;
            font-weight: 820;
        }}

        .eval-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.8rem;
            margin: 0.6rem 0 1rem;
        }}

        .eval-pill {{
            border-radius: 18px;
            padding: 0.94rem;
            background: #fbfbfd;
            border: 1px solid rgba(0,0,0,0.04);
        }}

        .eval-pill span {{
            display: block;
            color: #86868b;
            font-size: 0.74rem;
            font-weight: 850;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.18rem;
        }}

        .eval-pill strong {{
            color: #1d1d1f;
            font-size: 1.28rem;
            font-weight: 850;
        }}

        .report-block {{
            color: #27364f;
            background: #fbfbfd;
            border: 1px solid rgba(0,0,0,0.04);
            border-radius: 18px;
            padding: 1rem;
            overflow-x: auto;
            font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
            font-size: 0.84rem;
            line-height: 1.55;
            white-space: pre;
            margin-bottom: 1rem;
        }}

        @keyframes riseIn {{
            from {{ opacity: 0; transform: translateY(16px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @keyframes scaleFade {{
            from {{ opacity: 0; transform: translateY(10px) scale(0.985); }}
            to {{ opacity: 1; transform: translateY(0) scale(1); }}
        }}

        @media (max-width: 980px) {{
            .ws-header-grid {{
                grid-template-columns: 1fr;
            }}
            .metrics-grid, .eval-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
            .feature-grid, .placeholder-row {{
                grid-template-columns: 1fr;
            }}
        }}

        @media (max-width: 640px) {{
            .metrics-grid, .eval-grid {{
                grid-template-columns: 1fr;
            }}
            .upload-station, .prediction-card, .empty-card {{
                min-height: auto;
                padding: 24px;
            }}
            div[data-testid="stFileUploader"] {{
                margin: -250px 24px 0;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "entered_app" not in st.session_state:
        st.session_state.entered_app = False


def enter_workspace() -> None:
    st.session_state.entered_app = True


def exit_workspace() -> None:
    st.session_state.entered_app = False


def render_landing_background() -> None:
    components.html(
        """
        <div class="landing-scene" id="landingScene">
            <div class="scene-noise"></div>
            <div class="orb orb-a"></div>
            <div class="orb orb-b"></div>
            <div class="orb orb-c"></div>
            <div class="cursor-glow" id="cursorGlow"></div>
            <main class="landing-content">
                <h1>图像真伪，<br/>不该凭肉眼猜测。</h1>
            </main>
        </div>

        <style>
        html, body {
            margin: 0;
            overflow: hidden;
            background: transparent;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        .landing-scene {
            position: relative;
            min-height: 430px;
            border-radius: 42px;
            overflow: hidden;
            background:
                radial-gradient(circle at 18% 16%, rgba(0,113,227,0.42), transparent 30%),
                radial-gradient(circle at 84% 12%, rgba(139,92,246,0.36), transparent 31%),
                linear-gradient(135deg, #0a0a0a 0%, #050816 48%, #0b1020 100%);
            border: 1px solid rgba(255,255,255,0.12);
            box-shadow: 0 38px 120px rgba(0,0,0,0.58);
            isolation: isolate;
        }
        .scene-noise {
            position: absolute;
            inset: 0;
            opacity: 0.14;
            background-image:
                linear-gradient(rgba(255,255,255,0.045) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255,255,255,0.045) 1px, transparent 1px);
            background-size: 58px 58px;
            mask-image: radial-gradient(circle at 50% 38%, black, transparent 78%);
            z-index: 1;
        }
        .orb {
            position: absolute;
            border-radius: 999px;
            filter: blur(12px);
            opacity: 0.9;
            z-index: 0;
            animation: floatOrb 11s ease-in-out infinite alternate;
        }
        .orb-a {
            width: 540px;
            height: 540px;
            left: -170px;
            top: -150px;
            background: radial-gradient(circle, rgba(0,113,227,0.55), transparent 64%);
        }
        .orb-b {
            width: 480px;
            height: 480px;
            right: -110px;
            top: -120px;
            background: radial-gradient(circle, rgba(139,92,246,0.48), transparent 65%);
            animation-delay: -3s;
        }
        .orb-c {
            width: 520px;
            height: 320px;
            left: 34%;
            bottom: -170px;
            background: radial-gradient(circle, rgba(45,212,191,0.20), transparent 66%);
            animation-delay: -6s;
        }
        .cursor-glow {
            position: absolute;
            width: 360px;
            height: 360px;
            border-radius: 999px;
            background: radial-gradient(circle, rgba(147,197,253,0.20), transparent 68%);
            transform: translate(-50%, -50%);
            pointer-events: none;
            opacity: 0;
            transition: opacity 220ms ease;
            z-index: 2;
        }
        .landing-scene:hover .cursor-glow {
            opacity: 1;
        }
        .landing-content {
            position: relative;
            z-index: 3;
            min-height: 430px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
            padding: 36px 32px;
            animation: landingIn 900ms cubic-bezier(.2,.8,.2,1) both;
        }
        h1 {
            margin: 0;
            color: transparent;
            background: linear-gradient(135deg, #ffffff 10%, #e5e7eb 42%, #8cc8ff 72%, #c4b5fd 100%);
            -webkit-background-clip: text;
            background-clip: text;
            font-size: clamp(60px, 10vw, 118px);
            line-height: 0.96;
            font-weight: 920;
            letter-spacing: -0.07em;
        }
        @keyframes landingIn {
            from { opacity: 0; transform: translateY(24px) scale(0.985); }
            to { opacity: 1; transform: translateY(0) scale(1); }
        }
        @keyframes floatOrb {
            from { transform: translate3d(0,0,0) scale(1); }
            to { transform: translate3d(28px,18px,0) scale(1.06); }
        }
        @media (max-width: 720px) {
            .landing-scene, .landing-content { min-height: 480px; border-radius: 30px; }
            h1 { font-size: 60px; }
        }
        </style>

        <script>
        const scene = document.getElementById("landingScene");
        const glow = document.getElementById("cursorGlow");
        scene.addEventListener("mousemove", (event) => {
            const rect = scene.getBoundingClientRect();
            glow.style.left = `${event.clientX - rect.left}px`;
            glow.style.top = `${event.clientY - rect.top}px`;
        });
        </script>
        """,
        height=450,
        scrolling=False,
    )


def render_metric_cards() -> None:
    st.markdown(
        """
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">检测模型</div>
                <div class="metric-value">FFT + LBP + SVM</div>
                <div class="metric-note">融合特征</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">准确率</div>
                <div class="metric-value">85.79%</div>
                <div class="metric-note">测试集整体结果</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">特征维度</div>
                <div class="metric-value">33</div>
                <div class="metric-note">FFT 23 + LBP 10</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">检测任务</div>
                <div class="metric-value">真实 / AI</div>
                <div class="metric-note">二分类</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing_page() -> None:
    inject_global_css("landing")
    render_landing_background()
    _, center_col, _ = st.columns([1, 1.05, 1])
    with center_col:
        st.button("开始检测", use_container_width=True, on_click=enter_workspace)
    render_metric_cards()


def render_workspace_header() -> None:
    left_col, right_col = st.columns([4.4, 1.25])
    with left_col:
        st.markdown(
            """
            <div class="ws-kicker">检测工作区</div>
            <div class="workspace-title">AIGC 图像检测工作台</div>
            <div class="workspace-subtitle">
                上传图片，查看检测结果与特征处理过程。
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right_col:
        st.button("← 返回首页", use_container_width=True, on_click=exit_workspace)


def render_upload_station():
    st.markdown(
        """
        <div class="upload-station">
            <div class="panel-title">图片上传</div>
            <p class="panel-copy">支持 JPG、JPEG、PNG 格式。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return st.file_uploader(
        "上传图片",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )


def render_upload_preview(uploaded_file, original_image: Image.Image | None) -> None:
    if uploaded_file is None or original_image is None:
        return

    safe_name = html.escape(uploaded_file.name)
    image_b64 = pil_image_to_base64(original_image)
    st.markdown(
        f"""
        <div class="preview-card">
            <img src="data:image/png;base64,{image_b64}" alt="上传图片" />
            <div class="preview-meta-row">
                <span>{safe_name} · {original_image.width}×{original_image.height}</span>
                <span class="success-pill">图片加载成功</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_analysis_panel() -> None:
    st.markdown(
        """
        <div class="empty-card">
            <div class="empty-inner">
                <div class="empty-icon">AI</div>
                <div class="empty-title">等待图片上传</div>
                <div class="empty-copy">上传后将显示检测结果与特征图像。</div>
                <div class="placeholder-row">
                    <div class="placeholder-chip">FFT 特征</div>
                    <div class="placeholder-chip">LBP 特征</div>
                    <div class="placeholder-chip">SVM 判别</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_chip(title: str, value: int) -> str:
    return f'<div class="feature-chip"><span>{html.escape(title)}</span><strong>{value}</strong></div>'


def render_prediction_panel(result: dict) -> None:
    label = str(result["label"])
    is_real = label == "REAL"
    badge_class = "badge-real" if is_real else "badge-fake"
    zh_label = "真实图像" if is_real else "AI 生成图像"
    auxiliary_label = "REAL" if is_real else "FAKE"
    score = result.get("score")
    score_text = "当前模型不支持判别分数" if score is None else f"{float(score):.4f}"

    feature_cards = "".join(
        [
            render_feature_chip("FFT 特征维度", len(result["fft_feature"])),
            render_feature_chip("LBP 特征维度", len(result["lbp_feature"])),
            render_feature_chip("融合特征维度", len(result["fused_feature"])),
        ]
    )
    st.markdown(
        f"""
        <div class="prediction-card">
            <div class="result-badge {badge_class}">{auxiliary_label}</div>
            <div class="result-label">{zh_label}</div>
            <div class="result-zh">预测标签：{auxiliary_label}</div>
            <div class="score-box">
                <div class="score-label">SVM 决策得分</div>
                <div class="score-value">{score_text}</div>
                <div class="score-help">得分 &gt; 0 倾向于 AI 生成图像；得分 &lt; 0 倾向于真实图像</div>
            </div>
            <div class="feature-grid">{feature_cards}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_head(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="section-head">
            <div class="section-kicker">{html.escape(kicker)}</div>
            <div class="section-title">{html.escape(title)}</div>
            <p class="section-copy">{html.escape(copy)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_visuals(result: dict) -> None:
    col1, col2, col3 = st.columns(3)
    visuals = [
        (col1, "灰度输入图", image_array_to_display_rgb(result["gray"])),
        (col2, "FFT 对数功率谱", image_array_to_display_rgb(result["log_power"], cmap="magma")),
        (col3, "LBP 局部纹理图", image_array_to_display_rgb(result["lbp_image"], cmap="viridis")),
    ]

    for column, caption, image in visuals:
        with column:
            st.image(image, caption=caption, use_container_width=True)


def render_model_evaluation() -> None:
    with st.expander("查看模型整体性能与实验结果", expanded=False):
        st.markdown(
            """
            <div class="eval-grid">
                <div class="eval-pill"><span>准确率</span><strong>85.79%</strong></div>
                <div class="eval-pill"><span>精确率</span><strong>86.55%</strong></div>
                <div class="eval-pill"><span>召回率</span><strong>84.74%</strong></div>
                <div class="eval-pill"><span>F1 分数</span><strong>85.63%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if REPORT_PATH.exists():
            report_text = html.escape(REPORT_PATH.read_text(encoding="utf-8"))
            st.markdown(f'<div class="report-block">{report_text}</div>', unsafe_allow_html=True)
        else:
            st.info("未找到 evaluation_fused_linear.txt。")

        if CONFUSION_MATRIX_PATH.exists():
            st.image(
                str(CONFUSION_MATRIX_PATH),
                caption="融合特征 Linear SVM 混淆矩阵",
                use_container_width=True,
            )
        else:
            st.info("未找到 confusion_matrix_fused_linear.png。")


def render_workspace_page() -> None:
    inject_global_css("workspace")
    render_workspace_header()

    uploaded_file = None
    original_image = None
    result = None

    upload_col, result_col = st.columns([1, 1], gap="large")
    with upload_col:
        uploaded_file = render_upload_station()

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        try:
            original_image = Image.open(BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            st.error(f"图片读取失败，请确认文件格式正确：{exc}")
            return

        suffix = Path(uploaded_file.name).suffix.lower() or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(image_bytes)
            tmp_path = Path(tmp_file.name)

        try:
            result = predict_image(tmp_path)
        except Exception as exc:  # noqa: BLE001 - keep the demo page stable.
            st.error(f"预测失败：{type(exc).__name__}: {exc}")
            return

    if uploaded_file is not None and original_image is not None:
        with upload_col:
            render_upload_preview(uploaded_file, original_image)

    with result_col:
        if result is None:
            render_empty_analysis_panel()
        else:
            render_prediction_panel(result)

    if result is not None:
        render_section_head(
            "特征处理",
            "特征提取可视化",
            "查看灰度输入、频域特征与纹理特征。",
        )
        render_pipeline_visuals(result)

    render_section_head(
        "性能指标",
        "模型性能评估",
        "查看测试报告与混淆矩阵。",
    )
    render_model_evaluation()


def main() -> None:
    st.set_page_config(page_title="AIGC 图像检测", layout="wide")
    init_session_state()

    if not st.session_state.entered_app:
        render_landing_page()
    else:
        render_workspace_page()


if __name__ == "__main__":
    main()
