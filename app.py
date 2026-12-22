from __future__ import annotations

import base64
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
    initial_sidebar_state="collapsed",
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

SHORT_PAGE_LABELS = {
    "Home": "Home",
    "Vector Operations and Visualization": "Vector Lab",
    "Geometric Transformations": "Matrix Lab",
}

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
    candidates = [BASE_DIR / rel] + [BASE_DIR / folder / file_name for folder in folder_names] + [BASE_DIR / file_name]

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
            if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                if f.name.lower() == file_name.lower() or stem_lower in f.name.lower():
                    return f
    return None


def _resolve_logo_path() -> Path | None:
    for candidate in LOGO_CANDIDATES:
        found = _resolve_image_path(candidate)
        if found is not None:
            return found
    return None


def _fit_portrait(img: Image.Image, size: tuple[int, int] = (520, 440)) -> Image.Image:
    return ImageOps.fit(img.convert("RGB"), size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.35))


def _inject_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Instrument+Sans:wght@400;500;600;700&display=swap');

        :root {
            --paper: #faf7f2;
            --surface: #fffdf9;
            --ink: #141c24;
            --muted: #525c66;
            --line: #dfd7ca;
            --accent: #c2410c;
            --accent-soft: #fff1eb;
            --moss: #1f4e46;
            color-scheme: light;
        }

        html, body, .stApp {
            background-color: var(--paper) !important;
            color: var(--ink) !important;
            font-family: 'Instrument Sans', sans-serif;
            overflow-x: hidden;
        }

        .stApp {
            background-image:
                linear-gradient(to right, rgba(20, 28, 36, 0.03) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(20, 28, 36, 0.03) 1px, transparent 1px);
            background-size: 36px 36px;
        }

        .block-container {
            padding-top: 1.15rem;
            padding-bottom: 3rem;
            max-width: 1260px;
        }

        /* Paksa kontras teks label & caption di main & sidebar */
        .stApp [data-testid="stWidgetLabel"],
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp .stMarkdown p,
        .stApp .stCaption,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span {
            color: var(--ink) !important;
            opacity: 1 !important;
        }
        .stApp .stCaption {
            color: var(--muted) !important;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #f3ede3 !important;
            border-right: 1px solid var(--line);
            width: min(310px, 84vw) !important;
        }

        /* Sembunyikan hanya label atas radio navigasi (bukan label opsi) */
        section[data-testid="stSidebar"] .stRadio > div[data-testid="stWidgetLabel"] {
            display: none !important;
        }
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {
            display: flex !important;
            align-items: center;
            width: 100% !important;
            box-sizing: border-box;
            background-color: var(--surface) !important;
            border: 1px solid var(--line) !important;
            border-radius: 11px;
            padding: 10px 12px;
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label *,
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) * {
            color: var(--ink) !important;
        }
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) {
            background-color: var(--ink) !important;
            border-color: var(--ink) !important;
        }
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) * {
            color: #fffdf9 !important;
        }

        .v-brand-row {
            display: flex;
            align-items: center;
            gap: 11px;
            padding-bottom: 10px;
        }
        .v-brand-logo {
            width: 44px;
            height: 44px;
            object-fit: contain;
            border-radius: 10px;
            background: #ffffff;
            border: 1px solid var(--line);
            padding: 3px;
            flex-shrink: 0;
        }
        .v-brand-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.12rem;
            font-weight: 700;
            color: var(--ink);
        }
        .v-brand-sub {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--muted);
        }

        .v-sidebar-card {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 12px;
            margin-top: 10px;
            font-size: 0.83rem;
            color: var(--muted);
            line-height: 1.5;
        }

        /* Hero */
        .v-hero-band {
            background: var(--surface);
            border: 1px solid var(--line);
            border-top: 4px solid var(--accent);
            border-radius: 18px;
            padding: 22px 24px;
            margin-bottom: 16px;
        }
        .v-eyebrow {
            display: inline-block;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
            color: var(--accent) !important;
            background: var(--accent-soft);
            border: 1px solid #fed7c3;
            border-radius: 999px;
            padding: 4px 11px;
            margin-bottom: 8px;
        }
        .v-hero-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(1.85rem, 4vw, 3.1rem);
            font-weight: 700;
            line-height: 1.08;
            color: var(--ink);
            margin: 0 0 8px 0;
        }
        .v-hero-sub {
            font-size: 0.98rem;
            color: var(--muted);
            line-height: 1.55;
            margin-bottom: 14px;
        }
        .v-kpi-row {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 10px;
            border-top: 1px solid var(--line);
            padding-top: 12px;
        }
        .v-kpi-item {
            border-left: 3px solid var(--moss);
            padding-left: 10px;
        }
        .v-kpi-num {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.2rem;
            font-weight: 700;
            color: var(--ink);
        }
        .v-kpi-lbl {
            font-size: 0.8rem;
            color: var(--muted);
        }

        .v-section-head {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            border-bottom: 1px solid var(--line);
            padding-bottom: 6px;
            margin: 24px 0 12px 0;
        }
        .v-section-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.22rem;
            font-weight: 700;
            color: var(--ink);
            margin: 0;
        }
        .v-section-hint {
            font-size: 0.8rem;
            color: var(--muted);
            font-weight: 600;
        }

        .v-badge {
            display: inline-block;
            font-size: 11px;
            font-weight: 700;
            color: var(--moss);
            background: #edf5f3;
            border: 1px solid #cce3de;
            border-radius: 999px;
            padding: 2px 9px;
            margin-bottom: 6px;
        }
        .v-badge-leader {
            display: inline-block;
            font-size: 11px;
            font-weight: 700;
            color: var(--accent);
            background: var(--accent-soft);
            border: 1px solid #fed7c3;
            border-radius: 999px;
            padding: 2px 9px;
            margin-left: 6px;
        }
        .v-result-box {
            background: var(--paper);
            border: 1px solid var(--line);
            border-left: 4px solid var(--accent);
            border-radius: 10px;
            padding: 12px 14px;
            margin: 8px 0 12px 0;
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

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--surface) !important;
            border-color: var(--line) !important;
            border-radius: 16px !important;
        }

        /* Tombol utama & download: paksa warna teks terang di atas gelap */
        div.stButton > button,
        div.stDownloadButton > button {
            background-color: #141c24 !important;
            color: #fffdf9 !important;
            border: 1px solid #141c24 !important;
            border-radius: 10px !important;
            padding: 0.52rem 0.85rem !important;
            font-weight: 600 !important;
        }
        div.stButton > button *,
        div.stDownloadButton > button * {
            color: #fffdf9 !important;
        }
        div.stButton > button:hover,
        div.stDownloadButton > button:hover {
            background-color: #c2410c !important;
            border-color: #c2410c !important;
        }

        /* Chips outline */
        div[class*="st-key-chip_"] button {
            background-color: #fffdf9 !important;
            color: #141c24 !important;
            border: 1px solid #d5ccc0 !important;
            border-radius: 999px !important;
        }
        div[class*="st-key-chip_"] button * {
            color: #141c24 !important;
        }
        div[class*="st-key-chip_"] button:hover {
            background-color: #fff1eb !important;
            border-color: #c2410c !important;
        }
        div[class*="st-key-chip_"] button:hover * {
            color: #c2410c !important;
        }

        /* File uploader kontras terang */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #f6f2eb !important;
            border: 1px dashed #b8aea0 !important;
            color: #141c24 !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #141c24 !important;
            color: #fffdf9 !important;
            border: none !important;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.75rem;
                padding-right: 0.75rem;
            }
            .v-hero-band {
                padding: 16px;
            }
            .v-kpi-row {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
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


def _jump_to_op(op_name: str) -> None:
    st.session_state["vec_op"] = op_name
    st.session_state["vectoria_target_page"] = "Vector Operations and Visualization"


def _jump_to_transform(kind_name: str) -> None:
    st.session_state["geo_kind"] = kind_name
    st.session_state["geo_chain"] = False
    st.session_state["vectoria_target_page"] = "Geometric Transformations"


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


def _render_mobile_quick_bar(current_page: str) -> None:
    cols = st.columns(3, gap="small")
    for col, page in zip(cols, PAGES):
        label = SHORT_PAGE_LABELS[page]
        marker = "• " if current_page == page else ""
        col.button(
            f"{marker}{label}",
            key=f"quick_{page}",
            use_container_width=True,
            on_click=_go_to_page,
            args=(page,),
        )


def _render_interactive_chips(items: list[str], prefix: str, mode: str) -> None:
    cols = st.columns(2, gap="small")
    for idx, item in enumerate(items):
        cb = _jump_to_op if mode == "op" else _jump_to_transform
        cols[idx % 2].button(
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
            <div class="v-hero-sub">Interactive laboratory for 2D/3D vector operations, basis tracking, and homogeneous 3×3 geometric transformations.</div>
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
            st.subheader("Vector Operations and Visualization")
            st.write("Eight operations with LaTeX steps, angle presets, summary export, and PNG plots.")
            st.button("Open Vector Lab", use_container_width=True, key="btn_vec", on_click=_go_to_page, args=("Vector Operations and Visualization",))
    with c2:
        with st.container(border=True):
            st.subheader("Geometric Transformations")
            st.write("Single or chained 3×3 transforms with live basis vectors, comparison view, and reports.")
            st.button("Open Matrix Lab", use_container_width=True, key="btn_geo", on_click=_go_to_page, args=("Geometric Transformations",))

    st.markdown('<div class="v-section-head"><h2 class="v-section-title">Eight vector operations</h2><span class="v-section-hint">Tap to open</span></div>', unsafe_allow_html=True)
    _render_interactive_chips(EIGHT_OPS, "chip_op", "op")

    st.markdown('<div class="v-section-head"><h2 class="v-section-title">Five geometric transformations</h2><span class="v-section-hint">Tap to open</span></div>', unsafe_allow_html=True)
    _render_interactive_chips(FIVE_TRANSFORMS, "chip_geo", "geo")

    st.markdown(f'<div class="v-section-head"><h2 class="v-section-title">Team {TEAM_NAME}</h2><span class="v-section-hint">Industrial Engineering</span></div>', unsafe_allow_html=True)
    cols = st.columns(len(TEAM_MEMBERS), gap="medium")
    for col, member in zip(cols, TEAM_MEMBERS):
        with col:
            with st.container(border=True):
                photo_path = _resolve_image_path(member["photo"])
                img = _fit_portrait(Image.open(photo_path)) if photo_path else _avatar_fallback(member["name"], member["role"], member["batch"], member["major"])
                st.image(img, use_container_width=True)
                leader_badge = '<span class="v-badge-leader">Leader</span>' if member["role"].lower() == "team leader" else ""
                st.markdown(f'<span class="v-badge">{member["batch"]}</span>{leader_badge}', unsafe_allow_html=True)
                st.markdown(f"**{member['name']}**")
                st.caption(f"{member['role']} · {member['major']}")


def _col_vec_latex(vec: np.ndarray) -> str:
    rows = " \\\\ ".join(f"{v:g}" for v in vec)
    return f"\\begin{{pmatrix}} {rows} \\end{{pmatrix}}"


def _build_vector_report(op: str, a: np.ndarray, b: np.ndarray, k: float) -> str:
    norm_a, norm_b, dot_ab = float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.dot(a, b))
    lines = [
        f"# Team {TEAM_NAME} — {op}",
        f"Lecturer: {LECTURER_NAME} | {INSTITUTION_NAME}",
        f"A = {a.tolist()} (||A||={norm_a:.4f}), B = {b.tolist()} (||B||={norm_b:.4f}), k = {k:g}",
        f"A·B = {dot_ab:.4f}",
    ]
    if op == "Vector Addition":
        lines.append(f"Result = {(a + b).tolist()}")
    elif op == "Vector Subtraction":
        lines.append(f"Result = {(a - b).tolist()}")
    elif op == "Scalar Multiplication":
        lines.append(f"Result = {(k * a).tolist()}")
    elif op == "Cross Product" and len(a) == 3:
        lines.append(f"Result = {np.cross(a, b).tolist()}")
    elif op == "Vector Projection":
        denom = float(np.dot(b, b))
        lines.append(f"Result = {((dot_ab / denom) * b if denom > 0 else a * 0).tolist()}")
    return "\n".join(lines)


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
    st.caption("Formula, langkah numerik, dan plot diperbarui otomatis.")

    left, right = st.columns([1, 1.3], gap="medium")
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
            ax = a_cols[0].number_input("Ax", value=3.0, step=0.5, key="ax")
            ay = a_cols[1].number_input("Ay", value=2.0, step=0.5, key="ay")
            az = a_cols[2].number_input("Az", value=1.0, step=0.5, key="az") if dim == "3D" else 0.0

            st.markdown("**Vector B**")
            b_cols = st.columns(3 if dim == "3D" else 2)
            bx = b_cols[0].number_input("Bx", value=1.0, step=0.5, key="bx")
            by = b_cols[1].number_input("By", value=3.0, step=0.5, key="by")
            bz = b_cols[2].number_input("Bz", value=2.0, step=0.5, key="bz") if dim == "3D" else 0.0

            scalar = st.number_input("Scalar k", value=2.0, step=0.5, key="scalar_k")

    a = np.array([ax, ay, az] if dim == "3D" else [ax, ay], dtype=float)
    b = np.array([bx, by, bz] if dim == "3D" else [bx, by], dtype=float)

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

    with right:
        with st.container(border=True):
            st.subheader(f"{op} ({dim})")
            if dim == "2D":
                fig, ax_plot = plt.subplots(figsize=(6.2, 4.8))
                fig.patch.set_facecolor("#fffdf9")
                ax_plot.set_facecolor("#faf7f2")
                ax_plot.axhline(0, color="#94a3b8", linewidth=1)
                ax_plot.axvline(0, color="#94a3b8", linewidth=1)
                ax_plot.grid(True, linestyle="--", alpha=0.35)
                ax_plot.quiver(0, 0, a[0], a[1], angles="xy", scale_units="xy", scale=1, color="#141c24", width=0.012)
                ax_plot.text(a[0], a[1], f" A({a[0]:g}, {a[1]:g})", color="#141c24", fontweight="bold")
                ax_plot.quiver(0, 0, b[0], b[1], angles="xy", scale_units="xy", scale=1, color="#1f4e46", width=0.012)
                ax_plot.text(b[0], b[1], f" B({b[0]:g}, {b[1]:g})", color="#1f4e46", fontweight="bold")
                if result_vec is not None:
                    ax_plot.quiver(0, 0, result_vec[0], result_vec[1], angles="xy", scale_units="xy", scale=1, color="#c2410c", width=0.014)
                    ax_plot.text(result_vec[0], result_vec[1], f" R({result_vec[0]:.1f}, {result_vec[1]:.1f})", color="#c2410c", fontweight="bold")
                pts = [a, b] + ([result_vec] if result_vec is not None else [])
                lim = max(5.0, float(np.max(np.abs(np.vstack(pts)))) + 1.5)
                ax_plot.set_xlim(-lim, lim)
                ax_plot.set_ylim(-lim, lim)
                ax_plot.set_aspect("equal")
                st.pyplot(fig, use_container_width=True)
                st.download_button("Download plot (PNG)", data=_fig_to_png_bytes(fig), file_name="vector_plot_2d.png", mime="image/png", use_container_width=True)
                plt.close(fig)
            else:
                fig = plt.figure(figsize=(6.2, 4.8))
                fig.patch.set_facecolor("#fffdf9")
                ax3 = fig.add_subplot(111, projection="3d")
                ax3.quiver(0, 0, 0, a[0], a[1], a[2], color="#141c24", linewidth=2.2)
                ax3.quiver(0, 0, 0, b[0], b[1], b[2], color="#1f4e46", linewidth=2.2)
                if result_vec is not None:
                    ax3.quiver(0, 0, 0, result_vec[0], result_vec[1], result_vec[2], color="#c2410c", linewidth=2.5)
                pts = [a, b] + ([result_vec] if result_vec is not None else [])
                lim = max(4.0, float(np.max(np.abs(np.vstack(pts)))) + 1.0)
                ax3.set_xlim(-lim, lim)
                ax3.set_ylim(-lim, lim)
                ax3.set_zlim(-lim, lim)
                st.pyplot(fig, use_container_width=True)
                st.download_button("Download plot (PNG)", data=_fig_to_png_bytes(fig), file_name="vector_plot_3d.png", mime="image/png", use_container_width=True)
                plt.close(fig)

    with st.container(border=True):
        st.subheader("Step-by-step & Summary")
        dot_ab = float(np.dot(a, b))
        norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        st.markdown('<div class="v-result-box">', unsafe_allow_html=True)
        if result_vec is not None:
            st.latex(f"\\text{{Result}} = {_col_vec_latex(result_vec)}")
        elif op == "Dot Product":
            st.latex(f"\\mathbf{{A}}\\cdot\\mathbf{{B}} = {dot_ab:.4f}")
        elif op == "Vector Magnitude":
            st.latex(rf"\|\mathbf{{A}}\| = {norm_a:.4f}, \quad \|\mathbf{{B}}\| = {norm_b:.4f}")
        else:
            denom = norm_a * norm_b
            cos_val = max(-1.0, min(1.0, dot_ab / denom)) if denom > 0 else 0.0
            st.latex(f"\\theta = {math.degrees(math.acos(cos_val)):.2f}^\\circ")
        st.markdown("</div>", unsafe_allow_html=True)

        report = _build_vector_report(op, a, b, scalar)
        st.code(report, language="markdown")
        st.download_button("Export summary (.md)", data=report.encode("utf-8"), file_name="nyhix_vector_summary.md", mime="text/markdown", use_container_width=True)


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


def _render_transform_page() -> None:
    st.markdown('<div class="v-eyebrow">Matrix Lab</div>', unsafe_allow_html=True)
    st.title("Geometric Transformations")
    st.caption("Upload gambar atau pakai demo, lalu cek matriks 3×3, basis vektor, dan perbandingan.")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown("**1. Image**")
            uploaded = st.file_uploader("Upload PNG/JPG/JPEG", type=["png", "jpg", "jpeg"])
            if not uploaded:
                st.image(_demo_image(), caption="Demo image", use_container_width=True)
        with c2:
            st.markdown("**2. Mode**")
            kind = st.selectbox("Transformation", FIVE_TRANSFORMS, key="geo_kind")
            chain_mode = st.toggle("Chained (Rot → Scale → Trans)", value=False, key="geo_chain")
            show_basis = st.toggle("Show basis (î, ĵ)", value=True, key="geo_basis")
            st.button("Reset parameters", key="btn_reset_geo", use_container_width=True, on_click=_reset_geo_params)
        with c3:
            st.markdown("**3. Parameters**")
            angle = st.session_state.get("geo_angle", 30.0)
            scale = st.session_state.get("geo_scale", 1.0)
            shear = st.session_state.get("geo_shear", 0.2)
            tx = st.session_state.get("geo_tx", 25)
            ty = st.session_state.get("geo_ty", 15)
            if chain_mode:
                angle = st.slider("Angle (°)", -180.0, 180.0, value=angle, key="geo_angle")
                scale = st.slider("Scale", 0.3, 2.0, value=scale, step=0.1, key="geo_scale")
                tx = st.slider("Translate X", -120, 120, value=tx, key="geo_tx")
                ty = st.slider("Translate Y", -120, 120, value=ty, key="geo_ty")
            elif kind == "Rotation":
                angle = st.slider("Angle (°)", -180.0, 180.0, value=angle, key="geo_angle")
            elif kind == "Scaling":
                scale = st.slider("Scale", 0.3, 2.0, value=scale, step=0.1, key="geo_scale")
            elif kind == "Shearing":
                shear = st.slider("Shear X", -1.0, 1.0, value=shear, step=0.05, key="geo_shear")
            elif kind == "Translation":
                tx = st.slider("Translate X", -120, 120, value=tx, key="geo_tx")
                ty = st.slider("Translate Y", -120, 120, value=ty, key="geo_ty")
            else:
                st.info("Reflection membalik gambar secara horizontal.")

    src = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB") if uploaded else _demo_image()
    w, h = src.size

    if chain_mode:
        s1, m1 = _apply_single_transform(src, "Rotation", angle, 1.0, 0.0, 0, 0)
        s2, m2 = _apply_single_transform(s1, "Scaling", 0.0, scale, 0.0, 0, 0)
        transformed, m3 = _apply_single_transform(s2, "Translation", 0.0, 1.0, 0.0, tx, ty)
        mat = m3 @ m2 @ m1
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
            i_vec, j_vec = (rot2 @ np.array([1.0, 0.0])) * scale, (rot2 @ np.array([0.0, 1.0])) * scale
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

        fig, ax = plt.subplots(figsize=(9.2, 4.1))
        fig.patch.set_facecolor("#fffdf9")
        ax.set_facecolor("#faf7f2")
        ax.plot(np.vstack([corners, corners[0]])[:, 0], np.vstack([corners, corners[0]])[:, 1], "--o", color="#141c24", label="Original")
        ax.fill(t_corners[:, 0], t_corners[:, 1], alpha=0.16, color="#c2410c")
        ax.plot(np.vstack([t_corners, t_corners[0]])[:, 0], np.vstack([t_corners, t_corners[0]])[:, 1], "-o", color="#c2410c", label="Transformed")
        if show_basis:
            bs = min(hw, hh) * 0.45
            ax.quiver(0, 0, i_vec[0] * bs, i_vec[1] * bs, angles="xy", scale_units="xy", scale=1, color="#dc2626", width=0.008)
            ax.quiver(0, 0, j_vec[0] * bs, j_vec[1] * bs, angles="xy", scale_units="xy", scale=1, color="#1f4e46", width=0.008)
        ax.axhline(0, color="#94a3b8", linewidth=1)
        ax.axvline(0, color="#94a3b8", linewidth=1)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with st.container(border=True):
        st.subheader("Matrix & Coordinates")
        label_m = "M_{\\text{total}}" if chain_mode else "M_{\\text{homog.}}"
        st.latex(f"{label_m} = \\begin{{pmatrix}} {mat[0,0]:.3f} & {mat[0,1]:.3f} & {mat[0,2]:.1f} \\\\ {mat[1,0]:.3f} & {mat[1,1]:.3f} & {mat[1,2]:.1f} \\\\ 0 & 0 & 1 \\end{{pmatrix}}")
        labels = ["Bottom-left", "Bottom-right", "Top-right", "Top-left"]
        st.dataframe(
            [{"Corner": labels[i], "Original": f"({corners[i,0]:.0f}, {corners[i,1]:.0f})", "Transformed": f"({t_corners[i,0]:.1f}, {t_corners[i,1]:.1f})"} for i in range(4)],
            use_container_width=True,
            hide_index=True,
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
            report = "\n".join(
                [f"# {mode_label}", *[f"{labels[i]}: ({t_corners[i,0]:.2f}, {t_corners[i,1]:.2f})" for i in range(4)]]
            )
            st.download_button("Download PNG", data=_img_to_png_bytes(transformed), file_name=f"transformed_{mode_label.lower()}.png", mime="image/png", use_container_width=True)
            st.download_button("Export report (.md)", data=report.encode("utf-8"), file_name=f"transform_{mode_label.lower()}.md", mime="text/markdown", use_container_width=True)

    with st.container(border=True):
        st.subheader("Before–After Comparison")
        comp_mode = st.radio("Comparison view", ["Blend overlay", "Absolute diff"], horizontal=True, key="geo_comp_mode")
        src_resized = src.resize(transformed.size, Image.Resampling.BILINEAR)
        if comp_mode == "Blend overlay":
            alpha = st.slider("Overlay opacity", 0.0, 1.0, value=0.5, step=0.05, key="geo_alpha")
            comp_img = Image.blend(src_resized, transformed, alpha=alpha)
        else:
            comp_img = ImageChops.difference(src_resized, transformed)
        st.image(comp_img, use_container_width=True)


def main() -> None:
    _inject_theme()

    if "vectoria_target_page" in st.session_state:
        st.session_state["vectoria_nav"] = st.session_state.pop("vectoria_target_page")
    if "vectoria_nav" not in st.session_state:
        st.session_state["vectoria_nav"] = PAGES[0]

    with st.sidebar:
        logo_path = _resolve_logo_path()
        if logo_path is not None:
            mime = "image/png" if logo_path.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
            st.markdown(
                f'<div class="v-brand-row"><img class="v-brand-logo" src="data:{mime};base64,{b64}" alt="Logo" />'
                f'<div><div class="v-brand-title">Team {TEAM_NAME}</div><div class="v-brand-sub">{INSTITUTION_NAME}</div></div></div>',
                unsafe_allow_html=True,
            )
        page = st.radio("Navigation", PAGES, key="vectoria_nav", label_visibility="collapsed")
        st.markdown("**Presenter Demos**")
        st.button("Demo: Orthogonal Dot", use_container_width=True, key="demo_ortho", on_click=_apply_presenter_demo, args=("ortho",))
        st.button("Demo: 3D Cross Product", use_container_width=True, key="demo_cross", on_click=_apply_presenter_demo, args=("cross3d",))
        st.button("Demo: Chained 45° + 1.2×", use_container_width=True, key="demo_chain", on_click=_apply_presenter_demo, args=("chain",))
        st.markdown(
            f'<div class="v-sidebar-card"><strong>Team:</strong> {TEAM_NAME} · Leader: Noviyanti<br><strong>Lecturer:</strong> {LECTURER_NAME}</div>',
            unsafe_allow_html=True,
        )

    _render_mobile_quick_bar(page)

    if page == "Home":
        _render_home_page()
    elif page == "Vector Operations and Visualization":
        _render_vector_page()
    else:
        _render_transform_page()


if __name__ == "__main__":
    main()