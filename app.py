from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps
import streamlit as st

st.set_page_config(
    page_title="Team NYHIX — Linear Algebra Laboratory",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="auto",
)

BASE_DIR = Path(__file__).resolve().parent
TEAM_NAME = "NYHIX"
INSTITUTION_NAME = "President University"
LECTURER_NAME = "Edwin Setiawan Nugraha"
LOGO_CANDIDATES = [
    "assets/presuniv_logo.png",
    "assets/presuniv_logo.jpg",
    "assets/presuniv_logo.jpeg",
    "assets/president_university.png",
    "assetsteam/presuniv_logo.png",
    "assetsteam/presuniv_logo.jpg",
    "assetsteam/presuniv_logo.jpeg",
    "assetsteam/logo.png",
    "assetsteam/logo.jpg",
    "presuniv_logo.png",
    "presuniv_logo.jpg",
    "logo.png",
    "logo.jpg",
]

TEAM_MEMBERS = [
    {
        "name": "Noviyanti Vandinputri",
        "role": "Team Leader",
        "batch": "Batch 2025",
        "major": "Industrial Engineering",
        "photo": "assetsteam/assetsteamnoviyanti.jpg",
    },
    {
        "name": "Halim",
        "role": "Team Member",
        "batch": "Batch 2025",
        "major": "Industrial Engineering",
        "photo": "assetsteam/assetsteamhalim.jpg",
    },
    {
        "name": "Yasif Maulana Nasrullah",
        "role": "Team Member",
        "batch": "Batch 2025",
        "major": "Industrial Engineering",
        "photo": "assetsteam/assetsteamyasif.jpg",
    },
]

PAGES = [
    "Home",
    "Vector Operations and Visualization",
    "Geometric Transformations",
]

EIGHT_OPS = [
    "Vector Addition",
    "Vector Subtraction",
    "Scalar Multiplication",
    "Dot Product",
    "Cross Product",
    "Vector Magnitude",
    "Angle Between Two Vectors",
    "Vector Projection",
]

FIVE_TRANSFORMS = [
    "Rotation",
    "Scaling",
    "Reflection",
    "Shearing",
    "Translation",
]


def _resolve_image_path(rel_path: str) -> Path | None:
    rel = Path(rel_path)
    file_name = rel.name
    stem_lower = rel.stem.lower()

    folder_names = [
        "assetsteam",
        "assets_team",
        "assets/team",
        "assets",
        "images",
        "img",
        "photos",
        "team",
    ]

    candidates = [BASE_DIR / rel]
    for folder in folder_names:
        candidates.append(BASE_DIR / folder / file_name)
    candidates.append(BASE_DIR / file_name)

    for base in candidates:
        if base.is_file():
            return base
        for ext in (".png", ".jpg", ".jpeg", ".webp", ".PNG", ".JPG", ".JPEG", ".WEBP"):
            alt = base.with_suffix(ext)
            if alt.is_file():
                return alt

    for sub in BASE_DIR.iterdir():
        if not sub.is_dir() or sub.name.startswith((".", "__")):
            continue
        for f in sub.rglob("*"):
            if not f.is_file():
                continue
            if f.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            fname_l = f.name.lower()
            if fname_l == file_name.lower() or stem_lower in fname_l:
                return f

    return None


def _resolve_logo_path() -> Path | None:
    for candidate in LOGO_CANDIDATES:
        found = _resolve_image_path(candidate)
        if found is not None:
            return found
    return None


def _fit_portrait(img: Image.Image, size: tuple[int, int] = (520, 440)) -> Image.Image:
    rgb = img.convert("RGB")
    return ImageOps.fit(rgb, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.35))


def _inject_vectoria_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Instrument+Sans:wght@400;500;600;700&display=swap');

        :root {
            --paper: #faf7f2;
            --surface: #fffdf9;
            --ink: #141c24;
            --muted: #5c6670;
            --line: #e4ddd2;
            --accent: #c2410c;
            --accent-soft: #fff1eb;
            --moss: #1f4e46;
        }

        html, body, .stApp {
            overflow-x: hidden;
        }

        .stApp {
            background-color: var(--paper);
            background-image:
                linear-gradient(to right, rgba(20, 28, 36, 0.032) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(20, 28, 36, 0.032) 1px, transparent 1px);
            background-size: 36px 36px;
            color: var(--ink);
            font-family: 'Instrument Sans', sans-serif;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: #f3ede3;
            border-right: 1px solid var(--line);
            max-width: 86vw;
        }
        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] .stCaption {
            color: var(--ink) !important;
        }

        .v-brand-row {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 4px 0 12px 0;
        }
        .v-brand-logo {
            width: 48px;
            height: 48px;
            object-fit: contain;
            border-radius: 10px;
            background: #ffffff;
            border: 1px solid var(--line);
            padding: 3px;
            flex-shrink: 0;
        }
        .v-brand-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.15rem;
            font-weight: 700;
            line-height: 1.15;
            color: var(--ink);
        }
        .v-brand-sub {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--muted);
        }

        /* Sembunyikan hanya label widget radio ('Navigation'), jangan sembunyikan opsi */
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
            display: none !important;
        }
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: 6px;
            width: 100%;
        }
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {
            display: flex !important;
            align-items: center;
            gap: 8px;
            width: 100% !important;
            box-sizing: border-box;
            background: var(--surface) !important;
            color: var(--ink) !important;
            border: 1px solid var(--line) !important;
            border-radius: 12px;
            padding: 10px 13px;
            font-weight: 700 !important;
            font-size: 0.9rem;
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label p,
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label span {
            color: inherit !important;
            opacity: 1 !important;
        }
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) {
            background: var(--ink) !important;
            border-color: var(--ink) !important;
            color: #fffdf9 !important;
        }

        .v-sidebar-card {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 12px 14px;
            margin-top: 12px;
        }
        .v-sidebar-meta {
            font-size: 0.83rem;
            font-weight: 600;
            color: var(--muted);
            line-height: 1.5;
            margin-bottom: 3px;
        }
        .v-sidebar-meta strong {
            color: var(--ink);
        }

        /* Hero */
        .v-hero-band {
            background: var(--surface);
            border: 1px solid var(--line);
            border-top: 4px solid var(--accent);
            border-radius: 20px;
            padding: 24px 26px;
            box-shadow: 0 10px 26px rgba(20, 28, 36, 0.045);
            margin-bottom: 18px;
        }
        .v-eyebrow {
            display: inline-block;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--accent);
            background: var(--accent-soft);
            border: 1px solid #fed7c3;
            border-radius: 999px;
            padding: 4px 12px;
            margin-bottom: 10px;
        }
        .v-hero-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(1.85rem, 4vw, 3.2rem);
            font-weight: 700;
            line-height: 1.08;
            letter-spacing: -0.025em;
            color: var(--ink);
            margin: 0 0 10px 0;
        }
        .v-hero-sub {
            font-size: 1rem;
            color: var(--muted);
            max-width: 700px;
            line-height: 1.58;
            margin-bottom: 16px;
        }
        .v-kpi-row {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            border-top: 1px solid var(--line);
            padding-top: 14px;
        }
        .v-kpi-item {
            border-left: 3px solid var(--moss);
            padding-left: 11px;
            min-width: 0;
        }
        .v-kpi-num {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--ink);
        }
        .v-kpi-lbl {
            font-size: 0.82rem;
            color: var(--muted);
            font-weight: 500;
        }

        .v-section-head {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 6px;
            border-bottom: 1px solid var(--line);
            padding-bottom: 8px;
            margin: 26px 0 12px 0;
        }
        .v-section-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--ink);
            margin: 0;
        }
        .v-section-hint {
            font-size: 0.82rem;
            color: var(--muted);
            font-weight: 600;
        }

        .v-badge {
            display: inline-block;
            font-size: 11.5px;
            font-weight: 700;
            color: var(--moss);
            background: #edf5f3;
            border: 1px solid #cce3de;
            border-radius: 999px;
            padding: 3px 10px;
            margin-bottom: 8px;
        }
        .v-badge-leader {
            display: inline-block;
            font-size: 11.5px;
            font-weight: 700;
            color: var(--accent);
            background: var(--accent-soft);
            border: 1px solid #fed7c3;
            border-radius: 999px;
            padding: 3px 10px;
            margin-left: 6px;
            margin-bottom: 8px;
        }
        .v-icon-box {
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: var(--accent-soft);
            border: 1px solid #fed7c3;
            color: var(--accent);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
            font-weight: 700;
            margin-bottom: 10px;
        }
        .v-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 24px;
            height: 24px;
            border-radius: 999px;
            background: var(--ink);
            color: #fffdf9;
            font-weight: 700;
            font-size: 0.8rem;
            margin-right: 8px;
        }
        .v-result-box {
            background: var(--paper);
            border: 1px solid var(--line);
            border-left: 4px solid var(--accent);
            border-radius: 12px;
            padding: 12px 16px;
            margin: 8px 0 14px 0;
            overflow-x: auto;
        }
        .v-note-box {
            background: var(--surface);
            border: 1px solid var(--line);
            border-left: 4px solid var(--moss);
            border-radius: 14px;
            padding: 16px 18px;
            color: var(--ink);
            line-height: 1.6;
        }
        .v-param-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 8px;
        }
        .v-param-table th {
            background: var(--ink);
            color: #fffdf9;
            text-align: left;
            padding: 8px 12px;
            border: 1px solid var(--line);
        }
        .v-param-table td {
            padding: 8px 12px;
            border: 1px solid var(--line);
            font-weight: 600;
            background: var(--surface);
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface);
            border-color: var(--line) !important;
            border-radius: 16px !important;
            box-shadow: 0 6px 18px rgba(20, 28, 36, 0.035);
        }

        div.stButton > button {
            background: var(--ink);
            color: #fffdf9;
            border: 1px solid var(--ink);
            border-radius: 11px;
            padding: 0.56rem 0.9rem;
            font-weight: 600;
            white-space: normal;
        }
        div.stButton > button:hover {
            background: var(--accent);
            border-color: var(--accent);
            color: #fffdf9;
        }

        div[class*="st-key-chip_"] button {
            background: var(--surface) !important;
            color: var(--ink) !important;
            border: 1px solid var(--line) !important;
            border-radius: 999px !important;
            padding: 0.44rem 0.8rem !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
        }
        div[class*="st-key-chip_"] button:hover {
            background: var(--accent-soft) !important;
            color: var(--accent) !important;
            border-color: var(--accent) !important;
        }

        section[data-testid="stSidebar"] div[class*="st-key-demo_"] button {
            background: var(--surface) !important;
            color: var(--ink) !important;
            border: 1px solid var(--line) !important;
            border-radius: 10px !important;
            text-align: left !important;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 1rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .v-hero-band {
                padding: 18px 18px;
                border-radius: 16px;
            }
            .v-kpi-row {
                grid-template-columns: 1fr;
                gap: 10px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _play_click_sound(enabled: bool) -> None:
    if not enabled:
        return
    st.components.v1.html(
        """
        <script>
        try {
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'sine';
            osc.frequency.value = 520;
            gain.gain.value = 0.03;
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start();
            osc.stop(ctx.currentTime + 0.05);
        } catch (e) {}
        </script>
        """,
        height=0,
    )


def _avatar_fallback(name: str, role: str, batch: str, major: str) -> Image.Image:
    initials = "".join(part[0] for part in name.split()[:2]).upper() or "N"
    img = Image.new("RGB", (520, 440), "#141c24")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([24, 24, 496, 416], radius=24, outline="#c2410c", width=3)
    draw.text((44, 52), f"{TEAM_NAME} · {role.upper()}", fill="#fed7c3")
    draw.text((44, 130), initials, fill="#fffdf9")
    draw.text((44, 270), name[:34], fill="#faf7f2")
    draw.text((44, 315), f"{batch} · {major}", fill="#cbd5e1")
    return img


def _demo_image() -> Image.Image:
    img = Image.new("RGB", (520, 360), "#faf7f2")
    draw = ImageDraw.Draw(img)
    draw.rectangle([36, 36, 484, 324], fill="#f3ede3", outline="#141c24", width=4)
    draw.ellipse([110, 80, 230, 200], fill="#141c24")
    draw.polygon([(290, 280), (370, 95), (450, 280)], fill="#c2410c")
    draw.line([(65, 270), (455, 95)], fill="#1f4e46", width=8)
    return img


def _img_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=180, bbox_inches="tight")
    return buf.getvalue()


def _go_to_page(target_page: str) -> None:
    st.session_state["vectoria_target_page"] = target_page
    _play_click_sound(st.session_state.get("sound_effects", False))


def _jump_to_op(op_name: str) -> None:
    st.session_state["vec_op"] = op_name
    st.session_state["vectoria_target_page"] = "Vector Operations and Visualization"
    _play_click_sound(st.session_state.get("sound_effects", False))


def _jump_to_transform(kind_name: str) -> None:
    st.session_state["geo_kind"] = kind_name
    st.session_state["geo_chain"] = False
    st.session_state["vectoria_target_page"] = "Geometric Transformations"
    _play_click_sound(st.session_state.get("sound_effects", False))


def _apply_presenter_demo(demo_key: str) -> None:
    if demo_key == "ortho":
        st.session_state["vec_dim"] = "2D"
        st.session_state["vec_op"] = "Dot Product"
        st.session_state["ax"], st.session_state["ay"] = 3.0, 0.0
        st.session_state["bx"], st.session_state["by"] = 0.0, 4.0
        st.session_state["vectoria_target_page"] = "Vector Operations and Visualization"
    elif demo_key == "cross3d":
        st.session_state["vec_dim"] = "3D"
        st.session_state["vec_op"] = "Cross Product"
        st.session_state["ax"], st.session_state["ay"], st.session_state["az"] = 2.0, 0.0, 0.0
        st.session_state["bx"], st.session_state["by"], st.session_state["bz"] = 0.0, 3.0, 0.0
        st.session_state["vectoria_target_page"] = "Vector Operations and Visualization"
    else:
        st.session_state["geo_chain"] = True
        st.session_state["geo_angle"] = 45.0
        st.session_state["geo_scale"] = 1.2
        st.session_state["geo_tx"] = 30
        st.session_state["geo_ty"] = -20
        st.session_state["vectoria_target_page"] = "Geometric Transformations"
    _play_click_sound(st.session_state.get("sound_effects", False))


def _render_interactive_chips(items: list[str], prefix: str, mode: str) -> None:
    cols = st.columns(2, gap="small")
    for idx, item in enumerate(items):
        with cols[idx % 2]:
            cb = _jump_to_op if mode == "op" else _jump_to_transform
            st.button(
                item,
                key=f"{prefix}_{idx}_{item}",
                use_container_width=True,
                on_click=cb,
                args=(item,),
            )


def _render_home_page() -> None:
    st.markdown(
        f"""
        <div class="v-hero-band">
            <div class="v-eyebrow">Team {TEAM_NAME} · {INSTITUTION_NAME}</div>
            <h1 class="v-hero-title">Linear Algebra, Visualized.</h1>
            <div class="v-hero-sub">Editorial laboratory for 2D/3D vector operations, basis tracking, and homogeneous 3×3 geometric transformations.</div>
            <div class="v-kpi-row">
                <div class="v-kpi-item"><div class="v-kpi-num">8 Ops</div><div class="v-kpi-lbl">2D &amp; 3D Vector Lab</div></div>
                <div class="v-kpi-item"><div class="v-kpi-num">5 + Chain</div><div class="v-kpi-lbl">3×3 Matrix Composition</div></div>
                <div class="v-kpi-item"><div class="v-kpi-num">î, ĵ Live</div><div class="v-kpi-lbl">Basis Vector Frame</div></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="v-icon-box">↗</div>', unsafe_allow_html=True)
            st.subheader("Vector Operations and Visualization")
            st.write(
                "Explore eight operations with step-by-step LaTeX derivations, angle/orthogonality presets, summary exports, and PNG plots."
            )
            st.button(
                "Open vector operations",
                use_container_width=True,
                key="btn_vec",
                on_click=_go_to_page,
                args=("Vector Operations and Visualization",),
            )

    with c2:
        with st.container(border=True):
            st.markdown('<div class="v-icon-box">⊞</div>', unsafe_allow_html=True)
            st.subheader("Geometric Transformations")
            st.write(
                "Apply single or chained 3×3 matrix transforms with live basis vectors, before/after comparison, and report exports."
            )
            st.button(
                "Open transformations",
                use_container_width=True,
                key="btn_geo",
                on_click=_go_to_page,
                args=("Geometric Transformations",),
            )

    st.markdown(
        '<div class="v-section-head"><h2 class="v-section-title">Eight vector operations</h2><span class="v-section-hint">Click to jump</span></div>',
        unsafe_allow_html=True,
    )
    _render_interactive_chips(EIGHT_OPS, "chip_op", "op")

    st.markdown(
        '<div class="v-section-head"><h2 class="v-section-title">Five geometric transformations</h2><span class="v-section-hint">Click to jump</span></div>',
        unsafe_allow_html=True,
    )
    _render_interactive_chips(FIVE_TRANSFORMS, "chip_geo", "geo")

    st.markdown(
        f'<div class="v-section-head"><h2 class="v-section-title">Team {TEAM_NAME}</h2><span class="v-section-hint">Industrial Engineering</span></div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(len(TEAM_MEMBERS), gap="medium")
    for col, member in zip(cols, TEAM_MEMBERS):
        with col:
            with st.container(border=True):
                photo_path = _resolve_image_path(member["photo"])
                if photo_path is not None:
                    fitted = _fit_portrait(Image.open(photo_path))
                    st.image(fitted, use_container_width=True)
                else:
                    st.image(
                        _avatar_fallback(
                            member["name"],
                            member["role"],
                            member["batch"],
                            member["major"],
                        ),
                        use_container_width=True,
                    )
                leader_badge = (
                    '<span class="v-badge-leader">Leader</span>'
                    if member["role"].lower() == "team leader"
                    else ""
                )
                st.markdown(
                    f'<span class="v-badge">{member["batch"]}</span>{leader_badge}',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{member['name']}**")
                st.caption(member["role"])
                st.caption(member["major"])

    with st.expander("Linear Algebra Quick Reference"):
        st.markdown(
            "- **Orthogonality:** $\\mathbf{A}\\cdot\\mathbf{B} = 0$ (angle $= 90^\\circ$).\n"
            "- **Parallelism:** $\\mathbf{A} = c\\mathbf{B}$ or $\\|\\mathbf{A}\\times\\mathbf{B}\\| = 0$ in 3D.\n"
            "- **Homogeneous composition:** $M_{\\text{total}} = M_3 M_2 M_1$ applied right-to-left on $(x, y, 1)^T$."
        )


def _col_vec_latex(vec: np.ndarray) -> str:
    rows = " \\\\ ".join(f"{v:g}" for v in vec)
    return f"\\begin{{pmatrix}} {rows} \\end{{pmatrix}}"


def _step_header(num: int, title: str) -> None:
    st.markdown(f'<span class="v-step-num">{num}</span> **{title}**', unsafe_allow_html=True)


def _build_vector_report(op: str, a: np.ndarray, b: np.ndarray, k: float) -> str:
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    dot_ab = float(np.dot(a, b))
    lines = [
        f"# Team {TEAM_NAME} — {op}",
        f"Team: {TEAM_NAME} | Institution: {INSTITUTION_NAME} | Lecturer: {LECTURER_NAME}",
        f"Vector A: {a.tolist()} (||A|| = {norm_a:.4f})",
        f"Vector B: {b.tolist()} (||B|| = {norm_b:.4f})",
        f"Scalar k: {k:g}",
        f"Dot Product A·B: {dot_ab:.4f}",
    ]
    if op == "Vector Addition":
        lines.append(f"Result: {(a + b).tolist()}")
    elif op == "Vector Subtraction":
        lines.append(f"Result: {(a - b).tolist()}")
    elif op == "Scalar Multiplication":
        lines.append(f"Result: {(k * a).tolist()}")
    elif op == "Cross Product" and len(a) == 3:
        lines.append(f"Result: {np.cross(a, b).tolist()}")
    elif op == "Vector Projection":
        denom = float(np.dot(b, b))
        proj = (dot_ab / denom) * b if denom > 0 else a * 0
        lines.append(f"Result: {proj.tolist()}")
    return "\n".join(lines)


def _render_calculation_breakdown(op: str, a: np.ndarray, b: np.ndarray, k: float) -> None:
    with st.container(border=True):
        st.subheader(f"{op}: calculation")
        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        dot_ab = float(np.dot(a, b))

        if op == "Vector Addition":
            res = a + b
            _step_header(1, "Formula")
            st.latex(r"\mathbf{A} + \mathbf{B} = \begin{pmatrix} a_1 + b_1 \\ a_2 + b_2 \end{pmatrix}" if len(a) == 2 else r"\mathbf{A} + \mathbf{B} = \mathbf{a} + \mathbf{b}")
            _step_header(2, "Numerical calculation")
            st.latex(f"\\mathbf{{A}} + \\mathbf{{B}} = {_col_vec_latex(a)} + {_col_vec_latex(b)} = {_col_vec_latex(res)}")
            _step_header(3, "Result")
            st.markdown('<div class="v-result-box">', unsafe_allow_html=True)
            st.latex(f"\\mathbf{{A}} + \\mathbf{{B}} = {_col_vec_latex(res)}")
            st.markdown("</div>", unsafe_allow_html=True)
            _step_header(4, "Interpretation")
            st.write(
                f"Vector addition combines two displacements. Its norm is |A + B| = {np.linalg.norm(res):.4f}, "
                f"which satisfies the triangle inequality against |A| + |B| = {norm_a + norm_b:.4f}."
            )
        elif op == "Vector Subtraction":
            res = a - b
            _step_header(1, "Formula")
            st.latex(r"\mathbf{A} - \mathbf{B}")
            _step_header(2, "Numerical calculation")
            st.latex(f"\\mathbf{{A}} - \\mathbf{{B}} = {_col_vec_latex(a)} - {_col_vec_latex(b)} = {_col_vec_latex(res)}")
            _step_header(3, "Result")
            st.markdown('<div class="v-result-box">', unsafe_allow_html=True)
            st.latex(f"\\mathbf{{A}} - \\mathbf{{B}} = {_col_vec_latex(res)}")
            st.markdown("</div>", unsafe_allow_html=True)
            _step_header(4, "Interpretation")
            st.write(f"Represents the displacement from B to A, with magnitude {np.linalg.norm(res):.4f}.")
        elif op == "Scalar Multiplication":
            res = k * a
            _step_header(1, "Formula")
            st.latex(r"k\mathbf{A}")
            _step_header(2, "Numerical calculation")
            st.latex(f"{k:g} \\cdot {_col_vec_latex(a)} = {_col_vec_latex(res)}")
            _step_header(3, "Result")
            st.markdown('<div class="v-result-box">', unsafe_allow_html=True)
            st.latex(f"k\\mathbf{{A}} = {_col_vec_latex(res)}")
            st.markdown("</div>", unsafe_allow_html=True)
            _step_header(4, "Interpretation")
            st.write(f"Scales the length of A by |k| = {abs(k):g} and reverses direction if k < 0.")
        elif op == "Dot Product":
            _step_header(1, "Formula")
            st.latex(r"\mathbf{A}\cdot\mathbf{B} = \sum a_i b_i")
            _step_header(2, "Numerical calculation")
            terms = " + ".join(f"({a[i]:g})({b[i]:g})" for i in range(len(a)))
            st.latex(f"\\mathbf{{A}}\\cdot\\mathbf{{B}} = {terms} = {dot_ab:.4f}")
            _step_header(3, "Result")
            st.markdown('<div class="v-result-box">', unsafe_allow_html=True)
            st.latex(f"\\mathbf{{A}}\\cdot\\mathbf{{B}} = {dot_ab:.4f}")
            st.markdown("</div>", unsafe_allow_html=True)
            _step_header(4, "Interpretation")
            st.write("Measures alignment between A and B: positive means acute, zero means orthogonal, negative means obtuse.")
        elif op == "Cross Product":
            _step_header(1, "Formula")
            st.latex(r"\mathbf{A}\times\mathbf{B}")
            if len(a) == 3:
                res = np.cross(a, b)
                _step_header(2, "Numerical calculation")
                st.latex(f"{_col_vec_latex(a)} \\times {_col_vec_latex(b)} = {_col_vec_latex(res)}")
                _step_header(3, "Result")
                st.markdown('<div class="v-result-box">', unsafe_allow_html=True)
                st.latex(f"\\mathbf{{A}}\\times\\mathbf{{B}} = {_col_vec_latex(res)}")
                st.markdown("</div>", unsafe_allow_html=True)
                _step_header(4, "Interpretation")
                st.write(f"Produces a vector perpendicular to both A and B with magnitude {np.linalg.norm(res):.4f}.")
            else:
                st.info("Switch Dimension to 3D to compute the 3D cross product.")
        elif op == "Vector Magnitude":
            _step_header(1, "Formula")
            st.latex(r"\|\mathbf{A}\| = \sqrt{\sum a_i^2}")
            _step_header(2, "Numerical calculation")
            st.latex(rf"\|\mathbf{{A}}\| = {norm_a:.4f}, \quad \|\mathbf{{B}}\| = {norm_b:.4f}")
            _step_header(3, "Result")
            st.markdown('<div class="v-result-box">', unsafe_allow_html=True)
            st.latex(rf"\|\mathbf{{A}}\| = {norm_a:.4f}")
            st.markdown("</div>", unsafe_allow_html=True)
            _step_header(4, "Interpretation")
            st.write("Euclidean length of the vector from the origin.")
        elif op == "Angle Between Two Vectors":
            denom = norm_a * norm_b
            cos_val = max(-1.0, min(1.0, dot_ab / denom)) if denom > 0 else 0.0
            deg = math.degrees(math.acos(cos_val)) if denom > 0 else 0.0
            _step_header(1, "Formula")
            st.latex(r"\theta = \arccos\!\left(\frac{\mathbf{A}\cdot\mathbf{B}}{\|\mathbf{A}\|\|\mathbf{B}\|}\right)")
            _step_header(2, "Numerical calculation")
            st.latex(f"\\cos\\theta = \\frac{{{dot_ab:.4f}}}{{{denom:.4f}}} = {cos_val:.4f} \\Rightarrow \\theta = {deg:.2f}^\\circ")
            _step_header(3, "Result")
            st.markdown('<div class="v-result-box">', unsafe_allow_html=True)
            st.latex(f"\\theta = {deg:.2f}^\\circ")
            st.markdown("</div>", unsafe_allow_html=True)
            _step_header(4, "Interpretation")
            st.write("Angle separating the two directed segments in space.")
        else:
            denom = float(np.dot(b, b))
            proj = (dot_ab / denom) * b if denom > 0 else a * 0
            _step_header(1, "Formula")
            st.latex(r"\operatorname{proj}_{\mathbf{B}}(\mathbf{A}) = \frac{\mathbf{A}\cdot\mathbf{B}}{\mathbf{B}\cdot\mathbf{B}}\mathbf{B}")
            _step_header(2, "Numerical calculation")
            st.latex(f"\\operatorname{{proj}}_{{\\mathbf{{B}}}}(\\mathbf{{A}}) = {_col_vec_latex(proj)}")
            _step_header(3, "Result")
            st.markdown('<div class="v-result-box">', unsafe_allow_html=True)
            st.latex(f"\\operatorname{{proj}}_{{\\mathbf{{B}}}}(\\mathbf{{A}}) = {_col_vec_latex(proj)}")
            st.markdown("</div>", unsafe_allow_html=True)
            _step_header(4, "Interpretation")
            st.write("Component of A lying along the direction of B.")

        st.download_button(
            "Export calculation summary (.md)",
            data=_build_vector_report(op, a, b, k).encode("utf-8"),
            file_name="nyhix_calculation_summary.md",
            mime="text/markdown",
        )


def _apply_vector_preset(preset: str) -> None:
    dim = st.session_state.get("vec_dim", "2D")
    if preset == "Orthogonal":
        st.session_state["ax"], st.session_state["ay"] = 3.0, 0.0
        st.session_state["bx"], st.session_state["by"] = 0.0, 4.0
        if dim == "3D":
            st.session_state["az"], st.session_state["bz"] = 0.0, 0.0
    elif preset == "Parallel":
        st.session_state["ax"], st.session_state["ay"] = 2.0, 3.0
        st.session_state["bx"], st.session_state["by"] = 4.0, 6.0
        if dim == "3D":
            st.session_state["az"], st.session_state["bz"] = 1.0, 2.0
    else:
        st.session_state["ax"], st.session_state["ay"] = 4.0, 1.0
        st.session_state["bx"], st.session_state["by"] = 2.0, 3.0
        if dim == "3D":
            st.session_state["az"], st.session_state["bz"] = 2.0, 1.0


def _render_vector_page() -> None:
    st.markdown('<div class="v-eyebrow">Vector Lab</div>', unsafe_allow_html=True)
    st.title("Vector Operations and Visualization")
    st.caption(
        "Choose an operation, enter the components, and the formula, the numerical steps and the plot all update together."
    )

    left, right = st.columns([1, 1.35], gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("Inputs")
            op = st.selectbox("Choose operation", EIGHT_OPS, key="vec_op")
            dim = st.radio("Dimension", ["2D", "3D"], horizontal=True, key="vec_dim")

            p1, p2, p3 = st.columns(3)
            p1.button("Orthogonal", use_container_width=True, on_click=_apply_vector_preset, args=("Orthogonal",))
            p2.button("Parallel", use_container_width=True, on_click=_apply_vector_preset, args=("Parallel",))
            p3.button("Acute", use_container_width=True, on_click=_apply_vector_preset, args=("Acute",))

            st.markdown("**Vector A**")
            a_cols = st.columns(3 if dim == "3D" else 2)
            ax = a_cols[0].number_input("x", value=3.0, step=0.5, key="ax")
            ay = a_cols[1].number_input("y", value=2.0, step=0.5, key="ay")
            az = a_cols[2].number_input("z", value=1.0, step=0.5, key="az") if dim == "3D" else 0.0

            st.markdown("**Vector B**")
            b_cols = st.columns(3 if dim == "3D" else 2)
            bx = b_cols[0].number_input("x ", value=1.0, step=0.5, key="bx")
            by = b_cols[1].number_input("y ", value=3.0, step=0.5, key="by")
            bz = b_cols[2].number_input("z ", value=2.0, step=0.5, key="bz") if dim == "3D" else 0.0

            scalar = st.number_input("Scalar k", value=2.0, step=0.5, key="scalar_k")

    a = np.array([ax, ay, az] if dim == "3D" else [ax, ay], dtype=float)
    b = np.array([bx, by, bz] if dim == "3D" else [bx, by], dtype=float)

    with right:
        with st.container(border=True):
            st.subheader(f"{op} ({dim})")
            result_vec = None
            if op == "Vector Addition":
                result_vec = a + b
            elif op == "Vector Subtraction":
                result_vec = a - b
            elif op == "Scalar Multiplication":
                result_vec = scalar * a
            elif op == "Cross Product" and dim == "3D":
                result_vec = np.cross(a, b)
            elif op == "Vector Projection":
                denom = float(np.dot(b, b))
                result_vec = (float(np.dot(a, b)) / denom) * b if denom > 0 else a * 0

            if dim == "2D":
                fig, ax_plot = plt.subplots(figsize=(6.4, 5.0))
                fig.patch.set_facecolor("#fffdf9")
                ax_plot.set_facecolor("#faf7f2")
                ax_plot.axhline(0, color="#94a3b8", linewidth=1)
                ax_plot.axvline(0, color="#94a3b8", linewidth=1)
                ax_plot.grid(True, linestyle="--", alpha=0.35)

                ax_plot.quiver(0, 0, a[0], a[1], angles="xy", scale_units="xy", scale=1, color="#141c24", width=0.012)
                ax_plot.text(a[0], a[1], f" A({a[0]:g}, {a[1]:g})", color="#141c24", fontweight="bold")

                ax_plot.quiver(0, 0, b[0], b[1], angles="xy", scale_units="xy", scale=1, color="#1f4e46", width=0.012)
                ax_plot.text(b[0], b[1], f" B({b[0]:g}, {b[1]:g})", color="#1f4e46", fontweight="bold")

                if op == "Vector Addition" and result_vec is not None:
                    ax_plot.plot([a[0], result_vec[0]], [a[1], result_vec[1]], linestyle="--", color="#1f4e46", alpha=0.7)
                    ax_plot.plot([b[0], result_vec[0]], [b[1], result_vec[1]], linestyle="--", color="#141c24", alpha=0.7)

                if result_vec is not None:
                    ax_plot.quiver(0, 0, result_vec[0], result_vec[1], angles="xy", scale_units="xy", scale=1, color="#c2410c", width=0.014)
                    ax_plot.text(result_vec[0], result_vec[1], f" Result({result_vec[0]:.1f}, {result_vec[1]:.1f})", color="#c2410c", fontweight="bold")

                pts = [a, b] + ([result_vec] if result_vec is not None else [])
                lim = max(5.0, float(np.max(np.abs(np.vstack(pts)))) + 1.5)
                ax_plot.set_xlim(-lim, lim)
                ax_plot.set_ylim(-lim, lim)
                ax_plot.set_aspect("equal")
                ax_plot.set_xlabel("x-axis")
                ax_plot.set_ylabel("y-axis")
                st.pyplot(fig, use_container_width=True)
                st.download_button(
                    "Download plot (PNG)",
                    data=_fig_to_png_bytes(fig),
                    file_name="vector_plot_2d.png",
                    mime="image/png",
                )
                plt.close(fig)
            else:
                fig = plt.figure(figsize=(6.4, 5.0))
                fig.patch.set_facecolor("#fffdf9")
                ax3 = fig.add_subplot(111, projection="3d")
                ax3.quiver(0, 0, 0, a[0], a[1], a[2], color="#141c24", linewidth=2.2)
                ax3.text(a[0], a[1], a[2], " A", color="#141c24", fontweight="bold")
                ax3.quiver(0, 0, 0, b[0], b[1], b[2], color="#1f4e46", linewidth=2.2)
                ax3.text(b[0], b[1], b[2], " B", color="#1f4e46", fontweight="bold")
                if result_vec is not None:
                    ax3.quiver(0, 0, 0, result_vec[0], result_vec[1], result_vec[2], color="#c2410c", linewidth=2.5)
                    ax3.text(result_vec[0], result_vec[1], result_vec[2], " Result", color="#c2410c", fontweight="bold")
                pts = [a, b] + ([result_vec] if result_vec is not None else [])
                lim = max(4.0, float(np.max(np.abs(np.vstack(pts)))) + 1.0)
                ax3.set_xlim(-lim, lim)
                ax3.set_ylim(-lim, lim)
                ax3.set_zlim(-lim, lim)
                ax3.set_xlabel("X")
                ax3.set_ylabel("Y")
                ax3.set_zlabel("Z")
                st.pyplot(fig, use_container_width=True)
                st.download_button(
                    "Download plot (PNG)",
                    data=_fig_to_png_bytes(fig),
                    file_name="vector_plot_3d.png",
                    mime="image/png",
                )
                plt.close(fig)

    _render_calculation_breakdown(op, a, b, scalar)


def _matrix_for_kind(kind: str, w: int, h: int, angle_deg: float, scale: float, shear_x: float, tx: int, ty: int) -> np.ndarray:
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    if kind == "Rotation":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if kind == "Scaling":
        return np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]])
    if kind == "Reflection":
        return np.array([[-1.0, 0.0, float(w)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    if kind == "Shearing":
        return np.array([[1.0, shear_x, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return np.array([[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)], [0.0, 0.0, 1.0]])


def _apply_single_transform(img: Image.Image, kind: str, angle_deg: float, scale: float, shear_x: float, tx: int, ty: int) -> tuple[Image.Image, np.ndarray]:
    w, h = img.size
    matrix = _matrix_for_kind(kind, w, h, angle_deg, scale, shear_x, tx, ty)
    fill = (250, 247, 242)
    if kind == "Rotation":
        out = img.rotate(-angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=fill)
    elif kind == "Scaling":
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
        out = Image.new("RGB", (w, h), fill)
        out.paste(resized, ((w - nw) // 2, (h - nh) // 2))
    elif kind == "Reflection":
        out = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif kind == "Shearing":
        out = img.transform((w, h), Image.Transform.AFFINE, (1.0, shear_x, 0.0, 0.0, 1.0, 0.0), fillcolor=fill)
    else:
        out = img.transform((w, h), Image.Transform.AFFINE, (1.0, 0.0, -tx, 0.0, 1.0, -ty), fillcolor=fill)
    return out, matrix


def _reset_geo_params() -> None:
    st.session_state["geo_angle"] = 30.0
    st.session_state["geo_scale"] = 1.0
    st.session_state["geo_shear"] = 0.2
    st.session_state["geo_tx"] = 25
    st.session_state["geo_ty"] = 15


def _build_transform_report(mode_label: str, mat: np.ndarray, corners: np.ndarray, t_corners: np.ndarray) -> str:
    rows = "\n".join(
        f"- Corner {i+1}: ({corners[i,0]:.0f}, {corners[i,1]:.0f}) -> ({t_corners[i,0]:.2f}, {t_corners[i,1]:.2f})"
        for i in range(4)
    )
    mat_txt = "\n".join("  " + " ".join(f"{v:8.3f}" for v in r) for r in mat)
    return (
        f"# Team {TEAM_NAME} — Geometric Transformation ({mode_label})\n"
        f"Team: {TEAM_NAME} | Institution: {INSTITUTION_NAME} | Lecturer: {LECTURER_NAME}\n\n"
        f"Matrix:\n{mat_txt}\n\n"
        f"Corner Coordinates:\n{rows}\n"
    )


def _render_transform_page() -> None:
    st.markdown('<div class="v-eyebrow">Matrix Lab</div>', unsafe_allow_html=True)
    st.title("Geometric Transformations")
    st.caption(
        "Upload an image, pick a single or chained 3×3 matrix transformation, and inspect live basis vectors and coordinates."
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown("**1. Image**")
            uploaded = st.file_uploader("Upload a PNG, JPG or JPEG image", type=["png", "jpg", "jpeg"])
            if not uploaded:
                st.caption("No file uploaded yet, so the demonstration image is used.")
                st.image(_demo_image(), caption="Demo image preview", use_container_width=True)
        with c2:
            st.markdown("**2. Transformation**")
            kind = st.selectbox("Choose transformation", FIVE_TRANSFORMS, key="geo_kind")
            chain_mode = st.toggle("Chained mode (Rot → Scale → Trans)", value=False, key="geo_chain")
            show_basis = st.toggle("Show basis vectors (î, ĵ)", value=True, key="geo_basis")
            st.button("Reset all", key="btn_reset_geo", on_click=_reset_geo_params)
        with c3:
            st.markdown("**3. Parameters**")
            angle = st.session_state.get("geo_angle", 30.0)
            scale = st.session_state.get("geo_scale", 1.0)
            shear = st.session_state.get("geo_shear", 0.2)
            tx = st.session_state.get("geo_tx", 25)
            ty = st.session_state.get("geo_ty", 15)

            if chain_mode:
                angle = st.slider("Rotation angle (degrees)", -180.0, 180.0, value=angle, key="geo_angle")
                scale = st.slider("Scale factor", 0.3, 2.0, value=scale, step=0.1, key="geo_scale")
                tx = st.slider("Translate X", -120, 120, value=tx, key="geo_tx")
                ty = st.slider("Translate Y", -120, 120, value=ty, key="geo_ty")
            elif kind == "Rotation":
                angle = st.slider("Rotation angle (degrees)", -180.0, 180.0, value=angle, key="geo_angle")
            elif kind == "Scaling":
                scale = st.slider("Scale factor", 0.3, 2.0, value=scale, step=0.1, key="geo_scale")
            elif kind == "Shearing":
                shear = st.slider("Shear X", -1.0, 1.0, value=shear, step=0.05, key="geo_shear")
            elif kind == "Translation":
                tx = st.slider("Translate X", -120, 120, value=tx, key="geo_tx")
                ty = st.slider("Translate Y", -120, 120, value=ty, key="geo_ty")
            else:
                st.info("Reflection flips the image horizontally across the vertical axis.")

    src = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB") if uploaded else _demo_image()
    w, h = src.size

    if chain_mode:
        step1, m_rot = _apply_single_transform(src, "Rotation", angle, 1.0, 0.0, 0, 0)
        step2, m_scl = _apply_single_transform(step1, "Scaling", 0.0, scale, 0.0, 0, 0)
        transformed, m_trn = _apply_single_transform(step2, "Translation", 0.0, 1.0, 0.0, tx, ty)
        mat = m_trn @ m_scl @ m_rot
        mode_label = "Chained"
    else:
        transformed, mat = _apply_single_transform(src, kind, angle, scale, shear, tx, ty)
        mode_label = kind

    with st.container(border=True):
        st.subheader("Coordinate-plane view")
        hw, hh = w / 2.0, h / 2.0
        corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        rot2 = np.array([[c, -s], [s, c]])

        if chain_mode:
            t_corners = (corners @ rot2.T) * scale + np.array([tx, ty])
            i_vec = (rot2 @ np.array([1.0, 0.0])) * scale
            j_vec = (rot2 @ np.array([0.0, 1.0])) * scale
        elif kind == "Rotation":
            t_corners = corners @ rot2.T
            i_vec, j_vec = rot2 @ np.array([1.0, 0.0]), rot2 @ np.array([0.0, 1.0])
        elif kind == "Scaling":
            t_corners = corners * scale
            i_vec, j_vec = np.array([scale, 0.0]), np.array([0.0, scale])
        elif kind == "Reflection":
            t_corners = np.column_stack([-corners[:, 0], corners[:, 1]])
            i_vec, j_vec = np.array([-1.0, 0.0]), np.array([0.0, 1.0])
        elif kind == "Shearing":
            t_corners = np.column_stack([corners[:, 0] + shear * corners[:, 1], corners[:, 1]])
            i_vec, j_vec = np.array([1.0, 0.0]), np.array([shear, 1.0])
        else:
            t_corners = corners + np.array([tx, ty])
            i_vec, j_vec = np.array([1.0, 0.0]), np.array([0.0, 1.0])

        fig, ax = plt.subplots(figsize=(9.5, 4.3))
        fig.patch.set_facecolor("#fffdf9")
        ax.set_facecolor("#faf7f2")
        poly_orig = np.vstack([corners, corners[0]])
        poly_new = np.vstack([t_corners, t_corners[0]])
        ax.plot(poly_orig[:, 0], poly_orig[:, 1], "--o", color="#141c24", label="Original frame")
        ax.fill(poly_new[:, 0], poly_new[:, 1], alpha=0.16, color="#c2410c")
        ax.plot(poly_new[:, 0], poly_new[:, 1], "-o", color="#c2410c", label="Transformed frame")

        if show_basis:
            basis_scale = min(hw, hh) * 0.45
            ax.quiver(0, 0, i_vec[0] * basis_scale, i_vec[1] * basis_scale, angles="xy", scale_units="xy", scale=1, color="#dc2626", width=0.008)
            ax.text(i_vec[0] * basis_scale, i_vec[1] * basis_scale, " î", color="#dc2626", fontweight="bold")
            ax.quiver(0, 0, j_vec[0] * basis_scale, j_vec[1] * basis_scale, angles="xy", scale_units="xy", scale=1, color="#1f4e46", width=0.008)
            ax.text(j_vec[0] * basis_scale, j_vec[1] * basis_scale, " ĵ", color="#1f4e46", fontweight="bold")

        ax.axhline(0, color="#94a3b8", linewidth=1)
        ax.axvline(0, color="#94a3b8", linewidth=1)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlabel("x (px, origin at image centre)")
        ax.set_ylabel("y (px, up)")
        ax.legend(loc="best")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with st.container(border=True):
        p_col, m_col = st.columns([1, 1.8], gap="medium")
        with p_col:
            st.markdown('<h3 class="v-section-title">Parameters</h3>', unsafe_allow_html=True)
            if chain_mode:
                param_label, param_val = "Chain", f"{angle:g}°, {scale:g}×, ({tx},{ty})"
            elif kind == "Rotation":
                param_label, param_val = "Rotation angle θ", f"{angle:g}°"
            elif kind == "Scaling":
                param_label, param_val = "Scale factor", f"{scale:g}×"
            elif kind == "Shearing":
                param_label, param_val = "Shear X", f"{shear:g}"
            elif kind == "Translation":
                param_label, param_val = "Translation (Tx, Ty)", f"({tx}, {ty})"
            else:
                param_label, param_val = "Reflection", "Horizontal"
            st.markdown(
                f'<table class="v-param-table"><tr><th>Parameter</th><th>Value</th></tr>'
                f'<tr><td>{param_label}</td><td>{param_val}</td></tr></table>',
                unsafe_allow_html=True,
            )
        with m_col:
            st.markdown('<h3 class="v-section-title">Transformation matrix</h3>', unsafe_allow_html=True)
            label_m = "M_{\\text{total}}" if chain_mode else "M_{\\text{homog.}}"
            st.latex(
                f"{label_m} = \\begin{{pmatrix}} "
                f"{mat[0,0]:.3f} & {mat[0,1]:.3f} & {mat[0,2]:.1f} \\\\ "
                f"{mat[1,0]:.3f} & {mat[1,1]:.3f} & {mat[1,2]:.1f} \\\\ "
                f"0 & 0 & 1 \\end{{pmatrix}}"
            )
            st.latex(r"\begin{pmatrix} x' \\ y' \\ 1 \end{pmatrix} = M \begin{pmatrix} x \\ y \\ 1 \end{pmatrix}")

    bot_l, bot_r = st.columns([1.15, 1], gap="medium")
    with bot_l:
        with st.container(border=True):
            st.markdown('<h3 class="v-section-title">Corner coordinates</h3>', unsafe_allow_html=True)
            labels = ["Bottom-left", "Bottom-right", "Top-right", "Top-left"]
            rows = [
                {
                    "Corner": labels[i],
                    "Original (x, y)": f"({corners[i,0]:.0f}, {corners[i,1]:.0f})",
                    "Transformed (x', y')": f"({t_corners[i,0]:.2f}, {t_corners[i,1]:.2f})",
                }
                for i in range(4)
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
    with bot_r:
        st.markdown(
            '<div class="v-note-box"><strong>Why homogeneous coordinates?</strong><br><br>'
            "Rotation, scaling, reflection and shearing are <em>linear</em>: a 2×2 matrix maps (x, y) to (x', y') "
            "and always keeps the origin fixed. Translation moves the origin, so no 2×2 matrix can represent it. "
            "Writing each point as (x, y, 1) lets a 3×3 matrix do it, with Tx and Ty in the last column. "
            "This app uses 3×3 matrices so single and chained transforms multiply cleanly.</div>",
            unsafe_allow_html=True,
        )

    p1, p2 = st.columns(2, gap="medium")
    with p1:
        with st.container(border=True):
            st.markdown("**Original**")
            st.image(src, use_container_width=True)
    with p2:
        with st.container(border=True):
            st.markdown("**Transformed**")
            st.image(transformed, use_container_width=True)
            d1, d2 = st.columns(2)
            d1.download_button(
                "Download PNG",
                data=_img_to_png_bytes(transformed),
                file_name=f"transformed_{mode_label.lower()}.png",
                mime="image/png",
                use_container_width=True,
            )
            d2.download_button(
                "Export report (.md)",
                data=_build_transform_report(mode_label, mat, corners, t_corners).encode("utf-8"),
                file_name=f"transform_{mode_label.lower()}.md",
                mime="text/markdown",
                use_container_width=True,
            )

    with st.container(border=True):
        st.subheader("Before–After Comparison")
        comp_mode = st.radio(
            "Comparison view",
            ["Blend overlay", "Absolute diff"],
            horizontal=True,
            key="geo_comp_mode",
        )
        src_resized = src.resize(transformed.size, Image.Resampling.BILINEAR)
        if comp_mode == "Blend overlay":
            alpha = st.slider("Overlay opacity (Transformed)", 0.0, 1.0, value=0.5, step=0.05, key="geo_alpha")
            comp_img = Image.blend(src_resized, transformed, alpha=alpha)
        else:
            comp_img = ImageChops.difference(src_resized, transformed)
        st.image(comp_img, use_container_width=True)

    with st.expander("Notes & assumptions"):
        st.write(
            "Coordinate-plane corners use the image centre as the origin in pixels. "
            "Uploaded images are converted to RGB; very large images may be slower to transform in the browser."
        )


def main() -> None:
    _inject_vectoria_theme()

    if "vectoria_target_page" in st.session_state:
        st.session_state["vectoria_nav"] = st.session_state.pop("vectoria_target_page")

    if "vectoria_nav" not in st.session_state:
        st.session_state["vectoria_nav"] = PAGES[0]

    with st.sidebar:
        logo_path = _resolve_logo_path()
        if logo_path is not None:
            logo_bytes = logo_path.read_bytes()
            import base64
            mime = "image/png" if logo_path.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(logo_bytes).decode("ascii")
            st.markdown(
                f"""
                <div class="v-brand-row">
                    <img class="v-brand-logo" src="data:{mime};base64,{b64}" alt="Logo" />
                    <div>
                        <div class="v-brand-title">Team {TEAM_NAME}</div>
                        <div class="v-brand-sub">{INSTITUTION_NAME}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(f"## Team {TEAM_NAME}")
            st.caption("An Interactive Linear Algebra Laboratory")

        page = st.radio("Navigation", PAGES, key="vectoria_nav", label_visibility="collapsed")
        st.toggle("Sound effects", value=False, key="sound_effects")

        st.markdown("**Presenter Demos**")
        st.button("Demo: Orthogonal Dot", use_container_width=True, key="demo_ortho", on_click=_apply_presenter_demo, args=("ortho",))
        st.button("Demo: 3D Cross Product", use_container_width=True, key="demo_cross", on_click=_apply_presenter_demo, args=("cross3d",))
        st.button("Demo: Chained 45° + 1.2×", use_container_width=True, key="demo_chain", on_click=_apply_presenter_demo, args=("chain",))

        st.markdown(
            f"""
            <div class="v-sidebar-card">
                <div class="v-sidebar-meta">Explore vectors. Understand transformations.</div>
                <div class="v-sidebar-meta"><strong>Team:</strong> {TEAM_NAME} · Leader: Noviyanti</div>
                <div class="v-sidebar-meta"><strong>Lecturer:</strong> {LECTURER_NAME}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "Home":
        _render_home_page()
    elif page == "Vector Operations and Visualization":
        _render_vector_page()
    else:
        _render_transform_page()


if __name__ == "__main__":
    main()