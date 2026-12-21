"""Linear Algebra Studio: Interactive 2D/3D transformations, vector geometry, and image SVD lab."""

from __future__ import annotations

import io
import math

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from linalg_utils import (
    analyze_matrix,
    apply_centered_affine_image,
    compute_image_svd,
    create_sample_image,
    interpolate_matrix,
    projection_matrix_2d,
    reconstruct_svd_image,
    reflection_matrix_2d,
    rotation_matrix_2d,
    rotation_matrix_3d,
    scaling_matrix_2d,
    shear_matrix_2d,
    transform_points,
    unit_cube_edges,
    vector_pair_metrics,
)

st.set_page_config(
    page_title="Linear Algebra Studio",
    page_icon="📐",
    layout="wide",
)


def _format_matrix_latex(matrix: np.ndarray) -> str:
    rows = [" & ".join(f"{val:.2f}" for val in row) for row in matrix]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def _format_eigenvalue(val: complex) -> str:
    if abs(val.imag) < 1e-7:
        return f"{val.real:.3f}"
    sign = "+" if val.imag >= 0 else "-"
    return f"{val.real:.3f} {sign} {abs(val.imag):.3f}i"


def _select_2d_matrix(key_prefix: str) -> np.ndarray:
    preset = st.selectbox(
        "2D Transformation Preset",
        [
            "Custom 2×2",
            "Rotation",
            "Scaling",
            "Shear",
            "Reflection",
            "Projection",
        ],
        index=1,
        key=f"{key_prefix}_preset",
    )

    if preset == "Rotation":
        angle = st.slider("Rotation Angle (degrees)", -180, 180, 35, key=f"{key_prefix}_rot")
        return rotation_matrix_2d(angle)
    if preset == "Scaling":
        c1, c2 = st.columns(2)
        sx = c1.slider("Scale X", -2.5, 2.5, 1.5, 0.1, key=f"{key_prefix}_sx")
        sy = c2.slider("Scale Y", -2.5, 2.5, 0.75, 0.1, key=f"{key_prefix}_sy")
        return scaling_matrix_2d(sx, sy)
    if preset == "Shear":
        c1, c2 = st.columns(2)
        kx = c1.slider("Horizontal Shear (kx)", -2.0, 2.0, 0.7, 0.1, key=f"{key_prefix}_kx")
        ky = c2.slider("Vertical Shear (ky)", -2.0, 2.0, 0.0, 0.1, key=f"{key_prefix}_ky")
        return shear_matrix_2d(kx, ky)
    if preset == "Reflection":
        axis = st.radio("Reflection Axis", ["x", "y", "y=x"], horizontal=True, key=f"{key_prefix}_refl")
        return reflection_matrix_2d(axis)
    if preset == "Projection":
        angle = st.slider("Projection Line Angle (degrees)", -90, 90, 30, key=f"{key_prefix}_proj")
        return projection_matrix_2d(angle)

    c1, c2 = st.columns(2)
    a11 = c1.number_input("a₁₁", value=1.2, step=0.1, key=f"{key_prefix}_a11")
    a12 = c2.number_input("a₁₂", value=0.6, step=0.1, key=f"{key_prefix}_a12")
    a21 = c1.number_input("a₂₁", value=-0.3, step=0.1, key=f"{key_prefix}_a21")
    a22 = c2.number_input("a₂₂", value=1.1, step=0.1, key=f"{key_prefix}_a22")
    return np.array([[a11, a12], [a21, a22]], dtype=float)


def _plot_2d_transformation(
    matrix: np.ndarray,
    vec: np.ndarray,
    show_grid: bool,
    show_eig: bool,
    extent: float = 4.5,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.8, 6.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    grid_vals = np.arange(-6, 7, 1)
    line_samples = np.linspace(-6.5, 6.5, 40)

    # Original faint grid
    if show_grid:
        for g in grid_vals:
            ax.plot(line_samples, np.full_like(line_samples, g), color="#334155", lw=0.6, alpha=0.45)
            ax.plot(np.full_like(line_samples, g), line_samples, color="#334155", lw=0.6, alpha=0.45)

        # Transformed grid
        for g in grid_vals:
            horiz = np.column_stack([line_samples, np.full_like(line_samples, g)])
            vert = np.column_stack([np.full_like(line_samples, g), line_samples])
            th = transform_points(matrix, horiz)
            tv = transform_points(matrix, vert)
            ax.plot(th[:, 0], th[:, 1], color="#38bdf8", lw=0.85, alpha=0.55)
            ax.plot(tv[:, 0], tv[:, 1], color="#38bdf8", lw=0.85, alpha=0.55)

    # Unit square before and after
    unit_sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
    trans_sq = transform_points(matrix, unit_sq)
    ax.fill(unit_sq[:-1, 0], unit_sq[:-1, 1], color="#94a3b8", alpha=0.15)
    ax.plot(unit_sq[:, 0], unit_sq[:, 1], color="#94a3b8", ls="--", lw=1.2, label="Original unit square")
    ax.fill(trans_sq[:-1, 0], trans_sq[:-1, 1], color="#38bdf8", alpha=0.22)
    ax.plot(trans_sq[:, 0], trans_sq[:, 1], color="#38bdf8", lw=2.0, label="Transformed unit square")

    # Basis vectors i-hat and j-hat
    i_hat = matrix @ np.array([1.0, 0.0])
    j_hat = matrix @ np.array([0.0, 1.0])
    ax.quiver(0, 0, i_hat[0], i_hat[1], angles="xy", scale_units="xy", scale=1, color="#f97316", width=0.011, label="A·e₁")
    ax.quiver(0, 0, j_hat[0], j_hat[1], angles="xy", scale_units="xy", scale=1, color="#22c55e", width=0.011, label="A·e₂")

    # Input vector v and transformed A·v
    av = matrix @ vec
    ax.quiver(0, 0, vec[0], vec[1], angles="xy", scale_units="xy", scale=1, color="#cbd5e1", width=0.008, alpha=0.85, label="v")
    ax.quiver(0, 0, av[0], av[1], angles="xy", scale_units="xy", scale=1, color="#facc15", width=0.012, label="A·v")

    # Real eigenvectors
    if show_eig:
        analysis = analyze_matrix(matrix)
        for idx, val in enumerate(analysis.eigenvalues):
            if abs(val.imag) < 1e-7:
                ev = analysis.eigenvectors[:, idx].real
                norm = np.linalg.norm(ev)
                if norm > 1e-9:
                    unit_ev = ev / norm
                    span = np.array([-extent, extent])
                    ax.plot(
                        span * unit_ev[0],
                        span * unit_ev[1],
                        ls=":",
                        lw=1.4,
                        color="#e879f9",
                        alpha=0.85,
                        label="Real eigenspace" if idx == 0 else None,
                    )

    ax.axhline(0, color="#64748b", lw=1.0)
    ax.axvline(0, color="#64748b", lw=1.0)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    ax.set_title("2D Linear Transformation of Space", color="#f8fafc", fontsize=12, pad=10)
    fig.tight_layout()
    return fig


def _render_2d_tab() -> None:
    left, right = st.columns([1.05, 1.55], gap="large")

    with left:
        st.subheader("Transformation & Vector Controls")
        matrix = _select_2d_matrix("tab2d")
        t = st.slider("Interpolation t (I → A)", 0.0, 1.0, 1.0, 0.05, key="tab2d_interp")
        active_matrix = interpolate_matrix(matrix, t)

        st.markdown("**Test Vector $\\vec{v}$**")
        vc1, vc2 = st.columns(2)
        vx = vc1.number_input("vₓ", value=1.5, step=0.25, key="tab2d_vx")
        vy = vc2.number_input("vᵧ", value=1.0, step=0.25, key="tab2d_vy")
        vec = np.array([vx, vy], dtype=float)

        opt1, opt2 = st.columns(2)
        show_grid = opt1.checkbox("Show warped grid", value=True)
        show_eig = opt2.checkbox("Show real eigenspaces", value=True)
        extent = st.slider("Plot range", 2.5, 8.0, 4.5, 0.5)

        st.latex(rf"A_{{\text{{active}}}} = {_format_matrix_latex(active_matrix)}")

        analysis = analyze_matrix(active_matrix)
        m1, m2, m3 = st.columns(3)
        m1.metric("Determinant", f"{analysis.determinant:.3f}")
        m2.metric("Rank", f"{analysis.rank} / 2")
        m3.metric("Trace", f"{analysis.trace:.3f}")

        av = active_matrix @ vec
        st.caption(
            f"A·v = ({av[0]:.3f}, {av[1]:.3f}) | "
            f"Eigenvalues: {', '.join(_format_eigenvalue(ev) for ev in analysis.eigenvalues)}"
        )
        if not analysis.is_invertible:
            st.warning("Matrix is singular (det ≈ 0): area collapses to 0 and A is not invertible.")

    with right:
        fig = _plot_2d_transformation(active_matrix, vec, show_grid=show_grid, show_eig=show_eig, extent=extent)
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def _add_3d_vector_trace(fig: go.Figure, origin: np.ndarray, vec: np.ndarray, name: str, color: str, dash: str = "solid") -> None:
    end = origin + vec
    fig.add_trace(
        go.Scatter3d(
            x=[origin[0], end[0]],
            y=[origin[1], end[1]],
            z=[origin[2], end[2]],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=6, dash=dash),
            marker=dict(size=[2, 5], color=color),
        )
    )


def _render_3d_tab() -> None:
    left, right = st.columns([1.05, 1.55], gap="large")

    with left:
        st.subheader("3D Matrix & Vector Controls")
        preset = st.selectbox(
            "3D Transformation Preset",
            [
                "Euler Rotation",
                "Scaling",
                "Shear (X by Y/Z)",
                "Projection onto XY Plane",
                "Custom 3×3",
            ],
        )

        if preset == "Euler Rotation":
            c1, c2, c3 = st.columns(3)
            rx = c1.slider("Rx (°)", -180, 180, 20)
            ry = c2.slider("Ry (°)", -180, 180, 30)
            rz = c3.slider("Rz (°)", -180, 180, 25)
            matrix = rotation_matrix_3d(rx, ry, rz)
        elif preset == "Scaling":
            c1, c2, c3 = st.columns(3)
            sx = c1.slider("Sx", -2.5, 2.5, 1.4, 0.1)
            sy = c2.slider("Sy", -2.5, 2.5, 0.8, 0.1)
            sz = c3.slider("Sz", -2.5, 2.5, 1.2, 0.1)
            matrix = np.diag([sx, sy, sz])
        elif preset == "Shear (X by Y/Z)":
            c1, c2 = st.columns(2)
            sxy = c1.slider("X by Y", -1.5, 1.5, 0.6, 0.1)
            sxz = c2.slider("X by Z", -1.5, 1.5, 0.4, 0.1)
            matrix = np.array([[1.0, sxy, sxz], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        elif preset == "Projection onto XY Plane":
            matrix = np.diag([1.0, 1.0, 0.0])
        else:
            matrix = np.eye(3, dtype=float)
            for r in range(3):
                cols = st.columns(3)
                for c in range(3):
                    default = 1.0 if r == c else 0.0
                    matrix[r, c] = cols[c].number_input(
                        f"a{r + 1}{c + 1}",
                        value=default,
                        step=0.1,
                        key=f"m3d_{r}_{c}",
                    )

        st.markdown("**Vectors $\\vec{u}$ and $\\vec{v}$**")
        uc = st.columns(3)
        u = np.array(
            [
                uc[0].number_input("uₓ", value=1.2, step=0.2),
                uc[1].number_input("uᵧ", value=0.4, step=0.2),
                uc[2].number_input("u_z", value=0.8, step=0.2),
            ],
            dtype=float,
        )
        vc = st.columns(3)
        v = np.array(
            [
                vc[0].number_input("vₓ", value=-0.5, step=0.2),
                vc[1].number_input("vᵧ", value=1.3, step=0.2),
                vc[2].number_input("v_z", value=0.6, step=0.2),
            ],
            dtype=float,
        )

        show_cube = st.checkbox("Show original & transformed unit cube", value=True)
        show_cross = st.checkbox("Show cross product u × v", value=True)

        st.latex(rf"A = {_format_matrix_latex(matrix)}")
        analysis = analyze_matrix(matrix)
        metrics = vector_pair_metrics(u, v)

        m1, m2, m3 = st.columns(3)
        m1.metric("Det (Volume Scale)", f"{analysis.determinant:.3f}")
        m2.metric("Matrix Rank", f"{analysis.rank} / 3")
        angle_str = f"{metrics['angle_deg']:.1f}°" if metrics["angle_deg"] is not None else "N/A"
        m3.metric("Angle(u, v)", angle_str)

        cross = metrics["cross"]
        st.caption(
            f"u·v = {metrics['dot']:.3f} | "
            f"|u| = {metrics['norm_u']:.3f}, |v| = {metrics['norm_v']:.3f} | "
            f"u×v = ({cross[0]:.2f}, {cross[1]:.2f}, {cross[2]:.2f})"
        )

    with right:
        fig = go.Figure()
        origin = np.zeros(3)

        if show_cube:
            verts, edges = unit_cube_edges()
            t_verts = transform_points(matrix, verts)
            for idx, (a, b) in enumerate(edges):
                fig.add_trace(
                    go.Scatter3d(
                        x=[verts[a, 0], verts[b, 0]],
                        y=[verts[a, 1], verts[b, 1]],
                        z=[verts[a, 2], verts[b, 2]],
                        mode="lines",
                        line=dict(color="rgba(148,163,184,0.45)", width=2, dash="dash"),
                        name="Original unit cube",
                        showlegend=(idx == 0),
                    )
                )
                fig.add_trace(
                    go.Scatter3d(
                        x=[t_verts[a, 0], t_verts[b, 0]],
                        y=[t_verts[a, 1], t_verts[b, 1]],
                        z=[t_verts[a, 2], t_verts[b, 2]],
                        mode="lines",
                        line=dict(color="#38bdf8", width=3),
                        name="Transformed unit cube",
                        showlegend=(idx == 0),
                    )
                )

        # Transformed basis vectors
        _add_3d_vector_trace(fig, origin, matrix[:, 0], "A·e₁", "#f97316")
        _add_3d_vector_trace(fig, origin, matrix[:, 1], "A·e₂", "#22c55e")
        _add_3d_vector_trace(fig, origin, matrix[:, 2], "A·e₃", "#a855f7")

        # User vectors u, v and transformed A·u, A·v
        _add_3d_vector_trace(fig, origin, u, "u", "#cbd5e1", dash="dot")
        _add_3d_vector_trace(fig, origin, v, "v", "#94a3b8", dash="dot")
        _add_3d_vector_trace(fig, origin, matrix @ u, "A·u", "#facc15")
        _add_3d_vector_trace(fig, origin, matrix @ v, "A·v", "#fb7185")

        if show_cross and cross is not None:
            _add_3d_vector_trace(fig, origin, cross, "u × v", "#2dd4bf", dash="dash")

        fig.update_layout(
            title="Interactive 3D Linear Transformation & Vectors",
            height=640,
            margin=dict(l=0, r=0, t=42, b=0),
            scene=dict(
                xaxis_title="X",
                yaxis_title="Y",
                zaxis_title="Z",
                aspectmode="data",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=0.01, x=0.01),
        )
        st.plotly_chart(fig, width="stretch")


@st.cache_data(show_spinner=False)
def _cached_sample_image() -> bytes:
    buf = io.BytesIO()
    create_sample_image().save(buf, format="PNG")
    return buf.getvalue()


def _load_lab_image(uploaded_file) -> Image.Image:
    if uploaded_file is not None:
        return Image.open(uploaded_file)
    return Image.open(io.BytesIO(_cached_sample_image()))


def _render_image_lab_tab() -> None:
    top_l, top_r = st.columns([1.2, 1.0], gap="large")
    with top_l:
        uploaded = st.file_uploader(
            "Upload an image (PNG, JPG, WEBP) or use the built-in geometric sample",
            type=["png", "jpg", "jpeg", "webp"],
        )
    with top_r:
        mode = st.radio(
            "Image Linear Algebra Mode",
            ["2×2 Matrix Image Transform", "SVD Image Compression"],
            horizontal=True,
        )

    source_img = _load_lab_image(uploaded)

    if mode == "2×2 Matrix Image Transform":
        ctrl, view = st.columns([1.0, 1.6], gap="large")
        with ctrl:
            st.subheader("Centered Affine Matrix")
            matrix = _select_2d_matrix("img2d")
            st.latex(rf"M = {_format_matrix_latex(matrix)}")
            analysis = analyze_matrix(matrix)
            st.metric("Determinant (Area Factor)", f"{analysis.determinant:.3f}")

        with view:
            c_orig, c_trans = st.columns(2)
            c_orig.image(source_img, caption="Original Image", width="stretch")
            try:
                transformed = apply_centered_affine_image(source_img, matrix)
                c_trans.image(transformed, caption="Transformed Image (Pillow Affine)", width="stretch")
            except ValueError as exc:
                c_trans.error(str(exc))
        return

    # SVD Image Compression mode
    ctrl, view = st.columns([1.0, 1.6], gap="large")
    with ctrl:
        st.subheader("SVD Compression Controls")
        grayscale = st.checkbox("Convert to Grayscale (single matrix)", value=False)
        svd_data = compute_image_svd(source_img, grayscale=grayscale, max_dim=480)
        default_k = min(25, svd_data.max_rank)
        rank_k = st.slider(
            f"Rank k (top k singular values out of {svd_data.max_rank})",
            min_value=1,
            max_value=svd_data.max_rank,
            value=default_k,
        )
        recon_img, stats = reconstruct_svd_image(svd_data, rank_k)

        m1, m2 = st.columns(2)
        m1.metric("Explained Energy", f"{stats['energy_pct']:.2f}%")
        m2.metric("Relative Error", f"{stats['relative_error_pct']:.2f}%")
        m3, m4 = st.columns(2)
        psnr_str = "∞ dB" if math.isinf(stats["psnr_db"]) else f"{stats['psnr_db']:.2f} dB"
        m3.metric("PSNR", psnr_str)
        m4.metric("Storage vs Raw", f"{stats['storage_pct']:.1f}%")

        st.caption(
            f"Working dimensions: {svd_data.width}×{svd_data.height} "
            f"({'Grayscale' if grayscale else 'RGB'})."
        )

    with view:
        c_orig, c_recon = st.columns(2)
        c_orig.image(
            Image.fromarray(svd_data.original_array.astype(np.uint8)),
            caption="Original (resized if > 480px)",
            width="stretch",
        )
        c_recon.image(recon_img, caption=f"Rank-{int(stats['rank_k'])} SVD Approximation", width="stretch")

        # Plot singular values & cumulative energy with Plotly
        s_avg = np.mean(np.stack(svd_data.s_list, axis=0), axis=0)
        cum_energy = np.cumsum(s_avg ** 2) / np.sum(s_avg ** 2) * 100.0
        ranks = np.arange(1, len(s_avg) + 1)

        spectrum_fig = go.Figure()
        spectrum_fig.add_trace(
            go.Scatter(
                x=ranks,
                y=s_avg,
                name="Singular values σᵢ",
                line=dict(color="#38bdf8", width=2),
            )
        )
        spectrum_fig.add_trace(
            go.Scatter(
                x=ranks,
                y=cum_energy,
                name="Cumulative Energy (%)",
                yaxis="y2",
                line=dict(color="#facc15", width=2),
            )
        )
        spectrum_fig.add_vline(x=rank_k, line_dash="dash", line_color="#fb7185")
        spectrum_fig.update_layout(
            title="Singular Value Spectrum & Cumulative Energy",
            height=330,
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title="Rank Index k",
            yaxis=dict(title="σᵢ (log scale)", type="log"),
            yaxis2=dict(title="Energy (%)", overlaying="y", side="right", range=[0, 105]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        )
        st.plotly_chart(spectrum_fig, width="stretch")


def main() -> None:
    st.title("📐 Linear Algebra Studio")
    st.caption(
        "Interactive explorer for 2D/3D linear transformations, vector geometry, "
        "Pillow affine image warping, and SVD matrix compression."
    )

    tab_2d, tab_3d, tab_img = st.tabs(
        [
            "2D Matrix Transformations",
            "3D Vectors & Transformations",
            "Image Matrix & SVD Lab",
        ]
    )

    with tab_2d:
        _render_2d_tab()
    with tab_3d:
        _render_3d_tab()
    with tab_img:
        _render_image_lab_tab()


if __name__ == "__main__":
    main()
