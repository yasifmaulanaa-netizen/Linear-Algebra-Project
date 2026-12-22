from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import streamlit as st

st.set_page_config(
    page_title="Team NYHIX — Linear Algebra Laboratory",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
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
        @import url('https://fonts.googleapis.com/css2?family=Caveat:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        .stApp {
            background-color: #f8fafc;
            background-image: radial-gradient(#cbd5e1 0.85px, transparent 0.85px);
            background-size: 22px 22px;
            color: #0f172a;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ffffff 0%, #f1f5f9 100%);
            border-right: 1px solid #e2e8f0;
        }
        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] .stCaption {
            font-weight: 700 !important;
            color: #0f172a !important;
        }
        section[data-testid="stSidebar"] .stRadio label {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 10px 14px;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 6px;
            transition: all 0.16s ease;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            border-color: #6366f1;
            transform: translateX(2px);
        }
        section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
            background: linear-gradient(135deg, #162238 0%, #312e81 100%);
            border-color: #162238;
            color: #ffffff;
        }
        .v-sidebar-meta {
            font-size: 0.85rem;
            font-weight: 700;
            color: #334155;
            line-height: 1.5;
            margin-bottom: 4px;
        }
        .v-hero-card {
            background: linear-gradient(135deg, #ffffff 0%, #eef2ff 55%, #fef3c7 180%);
            border: 1px solid #e2e8f0;
            border-radius: 24px;
            padding: 34px 36px;
            box-shadow: 0 14px 36px rgba(15, 23, 42, 0.06);
            margin-bottom: 22px;
        }
        .v-eyebrow {
            display: inline-block;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #312e81;
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid #c7d2fe;
            border-radius: 999px;
            padding: 5px 12px;
            margin-bottom: 12px;
        }
        .v-hero-title {
            font-size: clamp(2.2rem, 4.2vw, 3.55rem);
            font-weight: 800;
            line-height: 1.05;
            letter-spacing: -0.03em;
            color: #0f172a;
            margin: 0 0 12px 0;
        }
        .v-hero-sub {
            font-size: 1.08rem;
            color: #475569;
            max-width: 700px;
            line-height: 1.58;
            margin-bottom: 8px;
        }
        .v-script {
            font-family: 'Caveat', cursive;
            font-size: 1.75rem;
            font-weight: 700;
            color: #6d28d9;
            margin-bottom: 4px;
        }
        .v-kpi-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
            margin: 8px 0 22px 0;
        }
        .v-kpi {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 18px;
            padding: 16px 20px;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
        }
        .v-kpi-num {
            font-size: 1.65rem;
            font-weight: 800;
            color: #162238;
        }
        .v-kpi-lbl {
            font-size: 0.88rem;
            font-weight: 600;
            color: #64748b;
        }
        .v-section-title {
            font-size: 1.25rem;
            font-weight: 800;
            color: #0f172a;
            border-bottom: 3px solid #6d28d9;
            display: inline-block;
            padding-bottom: 4px;
            margin: 22px 0 12px 0;
        }
        .v-badge {
            display: inline-block;
            font-size: 12px;
            font-weight: 700;
            color: #162238;
            background: #eef2ff;
            border: 1px solid #dbe4ff;
            border-radius: 999px;
            padding: 3px 10px;
            margin-bottom: 8px;
        }
        .v-badge-leader {
            display: inline-block;
            font-size: 12px;
            font-weight: 800;
            color: #991b1b;
            background: #fef2f2;
            border: 1px solid #fecaca;
            border-radius: 999px;
            padding: 3px 10px;
            margin-left: 6px;
            margin-bottom: 8px;
        }
        .v-icon-box {
            width: 46px;
            height: 46px;
            border-radius: 14px;
            background: linear-gradient(135deg, #eef2ff 0%, #ddd6fe 100%);
            color: #1e1b4b;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            font-weight: 800;
            margin-bottom: 14px;
        }
        .v-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 26px;
            height: 26px;
            border-radius: 999px;
            background: #162238;
            color: #ffffff;
            font-weight: 700;
            font-size: 0.85rem;
            margin-right: 8px;
        }
        .v-result-box {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-left: 4px solid #6d28d9;
            border-radius: 14px;
            padding: 14px 18px;
            margin: 8px 0 14px 0;
        }
        .v-note-box {
            background: linear-gradient(180deg, #f5f3ff 0%, #ede9fe 100%);
            border: 1px solid #ddd6fe;
            border-radius: 16px;
            padding: 18px 20px;
            color: #1e293b;
            line-height: 1.62;
        }
        .v-param-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 8px;
        }
        .v-param-table th {
            background: #1e293b;
            color: #ffffff;
            text-align: left;
            padding: 8px 12px;
            border: 1px solid #cbd5e1;
        }
        .v-param-table td {
            padding: 8px 12px;
            border: 1px solid #cbd5e1;
            font-weight: 600;
            background: #ffffff;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(255, 255, 255, 0.94);
            border-radius: 20px !important;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.045);
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            transform: translateY(-3px);
            box-shadow: 0 14px 30px rgba(49, 46, 129, 0.10);
            border-color: #c7d2fe !important;
        }
        div.stButton > button {
            background: linear-gradient(135deg, #162238 0%, #27385c 100%);
            color: #ffffff;
            border: none;
            border-radius: 12px;
            padding: 0.62rem 1rem;
            font-weight: 700;
            transition: all 0.16s ease;
        }
        div.stButton > button:hover {
            background: linear-gradient(135deg, #312e81 0%, #6d28d9 100%);
            color: #ffffff;
            transform: translateY(-1px);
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
    img = Image.new("RGB", (520, 440), "#162238")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([24, 24, 496, 416], radius=24, outline="#6366f1", width=3)
    draw.text((44, 52), f"{TEAM_NAME} · {role.upper()}", fill="#c7d2fe")
    draw.text((44, 130), initials, fill="#ffffff")
    draw.text((44, 270), name[:34], fill="#f8fafc")
    draw.text((44, 315), f"{batch} · {major}", fill="#cbd5e1")
    return img


def _demo_image() -> Image.Image:
    img = Image.new("RGB", (520, 360), "#f1f5f9")
    draw = ImageDraw.Draw(img)
    draw.rectangle([36, 36, 484, 324], fill="#e2e8f0", outline="#162238", width=4)
    draw.ellipse([110, 80, 230, 200], fill="#162238")
    draw.polygon([(290, 280), (370, 95), (450, 280)], fill="#6d28d9")
    draw.line([(65, 270), (455, 95)], fill="#ea580c", width=8)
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
    st.session_state["vectoria_target_page"] = "Geometric Transformations"
    _play_click_sound(st.session_state.get("sound_effects", False))


def _render_interactive_chips(items: list[str], prefix: str, mode: str) -> None:
    cols = st.columns(4 if len(items) >= 8 else 5, gap="small")
    for idx, item in enumerate(items):
        with cols[idx % len(cols)]:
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
        <div class="v-hero-card">
            <div class="v-eyebrow">Team {TEAM_NAME} · {INSTITUTION_NAME}</div>
            <h1 class="v-hero-title">Linear Algebra, Visualized.</h1>
            <div class="v-hero-sub">An interactive laboratory for exploring vector operations, basis vectors, and homogeneous geometric transformations.</div>
            <div class="v-script">Let's explore vectors in style.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="v-kpi-grid">
            <div class="v-kpi"><div class="v-kpi-num">8 Ops</div><div class="v-kpi-lbl">2D &amp; 3D Vector Lab</div></div>
            <div class="v-kpi"><div class="v-kpi-num">5 + Chain</div><div class="v-kpi-lbl">3×3 Matrix Transforms</div></div>
            <div class="v-kpi"><div class="v-kpi-num">î, ĵ Live</div><div class="v-kpi-lbl">Basis Vector Tracking</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="v-icon-box">↗</div>', unsafe_allow_html=True)
            st.subheader("Vector Operations and Visualization")
            st.write(
                "Enter 2D or 3D vectors and explore eight operations with formulas, step-by-step numbers, presets, and downloadable plots."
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
                "Upload an image and apply single or chained 3×3 matrix transformations with live basis vectors and matrix composition."
            )
            st.button(
                "Open transformations",
                use_container_width=True,
                key="btn_geo",
                on_click=_go_to_page,
                args=("Geometric Transformations",),
            )

    st.markdown('<div class="v-section-title">Eight vector operations (click to open)</div>', unsafe_allow_html=True)
    _render_interactive_chips(EIGHT_OPS, "chip_op", "op")

    st.markdown('<div class="v-section-title">Five geometric transformations (click to open)</div>', unsafe_allow_html=True)
    _render_interactive_chips(FIVE_TRANSFORMS, "chip_geo", "geo")

    st.markdown(f'<div class="v-section-title">Team {TEAM_NAME}</div>', unsafe_allow_html=True)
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


def _col_vec_latex(vec: np.ndarray) -> str:
    rows = " \\\\ ".join(f"{v:g}" for v in vec)
    return f"\\begin{{pmatrix}} {rows} \\end{{pmatrix}}"


def _step_header(num: int, title: str) -> None:
    st.markdown(f'<span class="v-step-num">{num}</span> **{title}**', unsafe_allow_html=True)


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
    st.markdown('<div class="v-script">See the mathematics come alive.</div>', unsafe_allow_html=True)
    st.title("Vector Operations and Visualization")
    st.caption(
        "Choose an operation, enter the components, and the formula, the numerical steps and the plot all update together."
    )

    left, right = st.columns([1, 1.35], gap="large")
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
                ax_plot.axhline(0, color="#94a3b8", linewidth=1)
                ax_plot.axvline(0, color="#94a3b8", linewidth=1)
                ax_plot.grid(True, linestyle="--", alpha=0.35)

                ax_plot.quiver(0, 0, a[0], a[1], angles="xy", scale_units="xy", scale=1, color="#162238", width=0.012)
                ax_plot.text(a[0], a[1], f" A({a[0]:g}, {a[1]:g})", color="#162238", fontweight="bold")

                ax_plot.quiver(0, 0, b[0], b[1], angles="xy", scale_units="xy", scale=1, color="#6d28d9", width=0.012)
                ax_plot.text(b[0], b[1], f" B({b[0]:g}, {b[1]:g})", color="#6d28d9", fontweight="bold")

                if op == "Vector Addition" and result_vec is not None:
                    ax_plot.plot([a[0], result_vec[0]], [a[1], result_vec[1]], linestyle="--", color="#6d28d9", alpha=0.7)
                    ax_plot.plot([b[0], result_vec[0]], [b[1], result_vec[1]], linestyle="--", color="#162238", alpha=0.7)

                if result_vec is not None:
                    ax_plot.quiver(0, 0, result_vec[0], result_vec[1], angles="xy", scale_units="xy", scale=1, color="#ea580c", width=0.014)
                    ax_plot.text(result_vec[0], result_vec[1], f" Result({result_vec[0]:.1f}, {result_vec[1]:.1f})", color="#ea580c", fontweight="bold")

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
                ax3 = fig.add_subplot(111, projection="3d")
                ax3.quiver(0, 0, 0, a[0], a[1], a[2], color="#162238", linewidth=2.2)
                ax3.text(a[0], a[1], a[2], " A", color="#162238", fontweight="bold")
                ax3.quiver(0, 0, 0, b[0], b[1], b[2], color="#6d28d9", linewidth=2.2)
                ax3.text(b[0], b[1], b[2], " B", color="#6d28d9", fontweight="bold")
                if result_vec is not None:
                    ax3.quiver(0, 0, 0, result_vec[0], result_vec[1], result_vec[2], color="#ea580c", linewidth=2.5)
                    ax3.text(result_vec[0], result_vec[1], result_vec[2], " Result", color="#ea580c", fontweight="bold")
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
    if kind == "Rotation":
        out = img.rotate(-angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(248, 250, 252))
    elif kind == "Scaling":
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
        out = Image.new("RGB", (w, h), (248, 250, 252))
        out.paste(resized, ((w - nw) // 2, (h - nh) // 2))
    elif kind == "Reflection":
        out = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif kind == "Shearing":
        out = img.transform((w, h), Image.Transform.AFFINE, (1.0, shear_x, 0.0, 0.0, 1.0, 0.0), fillcolor=(248, 250, 252))
    else:
        out = img.transform((w, h), Image.Transform.AFFINE, (1.0, 0.0, -tx, 0.0, 1.0, -ty), fillcolor=(248, 250, 252))
    return out, matrix


def _reset_geo_params() -> None:
    st.session_state["geo_angle"] = 30.0
    st.session_state["geo_scale"] = 1.0
    st.session_state["geo_shear"] = 0.2
    st.session_state["geo_tx"] = 25
    st.session_state["geo_ty"] = 15


def _render_transform_page() -> None:
    st.markdown('<div class="v-script">Transform the plane.</div>', unsafe_allow_html=True)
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
            chain_mode = st.toggle("Chained mode (Rotation → Scaling → Translation)", value=False, key="geo_chain")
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
    else:
        transformed, mat = _apply_single_transform(src, kind, angle, scale, shear, tx, ty)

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
        poly_orig = np.vstack([corners, corners[0]])
        poly_new = np.vstack([t_corners, t_corners[0]])
        ax.plot(poly_orig[:, 0], poly_orig[:, 1], "--o", color="#162238", label="Original frame")
        ax.fill(poly_new[:, 0], poly_new[:, 1], alpha=0.18, color="#6d28d9")
        ax.plot(poly_new[:, 0], poly_new[:, 1], "-o", color="#6d28d9", label="Transformed frame")

        if show_basis:
            basis_scale = min(hw, hh) * 0.45
            ax.quiver(0, 0, i_vec[0] * basis_scale, i_vec[1] * basis_scale, angles="xy", scale_units="xy", scale=1, color="#dc2626", width=0.008)
            ax.text(i_vec[0] * basis_scale, i_vec[1] * basis_scale, " î", color="#dc2626", fontweight="bold")
            ax.quiver(0, 0, j_vec[0] * basis_scale, j_vec[1] * basis_scale, angles="xy", scale_units="xy", scale=1, color="#16a34a", width=0.008)
            ax.text(j_vec[0] * basis_scale, j_vec[1] * basis_scale, " ĵ", color="#16a34a", fontweight="bold")

        ax.axhline(0, color="#94a3b8", linewidth=1)
        ax.axvline(0, color="#94a3b8", linewidth=1)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlabel("x (px, origin at image centre)")
        ax.set_ylabel("y (px, up)")
        ax.legend(loc="best")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with st.container(border=True):
        p_col, m_col = st.columns([1, 1.8], gap="large")
        with p_col:
            st.markdown('<div class="v-section-title">Parameters</div>', unsafe_allow_html=True)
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
            st.markdown('<div class="v-section-title">Transformation matrix</div>', unsafe_allow_html=True)
            label_m = "M_{\\text{total}}" if chain_mode else "M_{\\text{homog.}}"
            st.latex(
                f"{label_m} = \\begin{{pmatrix}} "
                f"{mat[0,0]:.3f} & {mat[0,1]:.3f} & {mat[0,2]:.1f} \\\\ "
                f"{mat[1,0]:.3f} & {mat[1,1]:.3f} & {mat[1,2]:.1f} \\\\ "
                f"0 & 0 & 1 \\end{{pmatrix}}"
            )
            st.latex(r"\begin{pmatrix} x' \\ y' \\ 1 \end{pmatrix} = M \begin{pmatrix} x \\ y \\ 1 \end{pmatrix}")

    bot_l, bot_r = st.columns([1.15, 1], gap="large")
    with bot_l:
        with st.container(border=True):
            st.markdown('<div class="v-section-title">Corner coordinates</div>', unsafe_allow_html=True)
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

    p1, p2 = st.columns(2, gap="large")
    with p1:
        with st.container(border=True):
            st.markdown("**Original**")
            st.image(src, use_container_width=True)
    with p2:
        with st.container(border=True):
            st.markdown("**Transformed**")
            st.image(transformed, use_container_width=True)
            st.download_button(
                "Download transformed image (PNG)",
                data=_img_to_png_bytes(transformed),
                file_name=f"transformed_{'chained' if chain_mode else kind.lower()}.png",
                mime="image/png",
            )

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
            l_col, t_col = st.columns([1, 2.4], vertical_alignment="center")
            with l_col:
                st.image(str(logo_path), use_container_width=True)
            with t_col:
                st.markdown(f"## Team {TEAM_NAME}")
                st.caption(INSTITUTION_NAME)
        else:
            st.markdown(f"## Team {TEAM_NAME}")
            st.caption("An Interactive Linear Algebra Laboratory")
        page = st.radio("Navigation", PAGES, key="vectoria_nav", label_visibility="collapsed")
        st.toggle("Sound effects", value=False, key="sound_effects")
        st.divider()
        st.markdown('<div class="v-sidebar-meta">Explore vectors. Understand transformations. Visualize mathematics.</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="v-sidebar-meta">Team: {TEAM_NAME} · Leader: Noviyanti</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="v-sidebar-meta">Lecturer: {LECTURER_NAME}</div>', unsafe_allow_html=True)

    if page == "Home":
        _render_home_page()
    elif page == "Vector Operations and Visualization":
        _render_vector_page()
    else:
        _render_transform_page()


if __name__ == "__main__":
    main()