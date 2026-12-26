"""Shared Streamlit UI rendering helpers, KPI cards, and Plotly dark styling."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from services.api_client import BackendAPIError, BigMartAPIClient, get_backend_url


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


def inject_custom_css() -> None:
    """Load custom CSS theme into the current Streamlit page."""
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_hero(badge: str, title: str, subtitle: str) -> None:
    """Render styled top hero banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{badge}</div>
            <h1 class="hero-title">{title}</h1>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    """Render a styled analytics KPI card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_card(title: str, detail: str) -> None:
    """Render a business insight card."""
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">{title}</div>
            <p class="insight-detail">{detail}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply consistent dark-navy and teal Plotly theme."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,27,51,0.55)",
        font=dict(color="#E2E8F0", family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=32, r=24, t=48, b=36),
        legend=dict(
            bgcolor="rgba(7,14,26,0.6)",
            bordercolor="rgba(56,189,248,0.2)",
            borderwidth=1,
        ),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
    )
    return fig


def check_and_render_sidebar_status() -> Optional[Dict[str, Any]]:
    """Render live FastAPI backend connection status in the sidebar."""
    client = BigMartAPIClient()
    health_data: Optional[Dict[str, Any]] = None
    err_msg: Optional[str] = None

    try:
        health_data = client.health()
    except BackendAPIError as exc:
        err_msg = str(exc)

    with st.sidebar:
        st.markdown("### BigMart Analytics")
        st.caption("Decision Tree & AdaBoost Sales Suite")

        if health_data and health_data.get("status") == "healthy":
            st.markdown(
                f"""
                <div class="api-status-box">
                    <div class="status-pill-ok">● API Connected</div>
                    <div style="font-size:0.78rem;color:#94A3B8;margin-top:0.45rem;">
                        Models: <strong style="color:#E2E8F0;">Ready (2/2)</strong><br/>
                        Records: <strong style="color:#E2E8F0;">{health_data.get('dataset_rows', 0):,}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif health_data:
            st.markdown(
                """
                <div class="api-status-box">
                    <div class="status-pill-err">● API Degraded</div>
                    <div style="font-size:0.78rem;color:#FCA5A5;margin-top:0.45rem;">
                        Models or dataset missing on backend.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="api-status-box">
                    <div class="status-pill-err">● API Offline</div>
                    <div style="font-size:0.78rem;color:#FCA5A5;margin-top:0.45rem;">
                        Backend unreachable.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if err_msg:
                st.caption(err_msg)

        with st.expander("API Endpoint Settings", expanded=False):
            current_url = get_backend_url()
            new_url = st.text_input(
                "FastAPI Backend URL",
                value=current_url,
                help="Configured via BACKEND_URL env/secret. Override temporarily here if needed.",
            )
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Apply", use_container_width=True):
                    st.session_state["backend_url_override"] = new_url.strip().rstrip("/")
                    st.rerun()
            with col2:
                if st.button("Reset", use_container_width=True):
                    st.session_state.pop("backend_url_override", None)
                    st.rerun()

    return health_data


def show_backend_error(exc: Exception) -> None:
    """Display clean user-friendly backend error banner."""
    st.error(
        f"**Backend Connection / API Error:** {exc}\n\n"
        f"Configured backend URL: `{get_backend_url()}`"
    )


@st.cache_resource
def _pyarrow_available() -> bool:
    try:
        import pyarrow.lib  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def render_dataframe(
    df: pd.DataFrame,
    use_container_width: bool = True,
    hide_index: bool = True,
    max_rows: int = 200,
) -> None:
    """Render DataFrame natively, falling back to styled HTML table if PyArrow DLL is blocked."""
    if _pyarrow_available():
        st.dataframe(df, use_container_width=use_container_width, hide_index=hide_index)
        return

    display_df = df.head(max_rows)
    cols = list(display_df.columns)
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    rows_html = []
    for _, row in display_df.iterrows():
        cells = "".join(
            f"<td>{html.escape('' if pd.isna(row[c]) else str(row[c]))}</td>"
            for c in cols
        )
        rows_html.append(f"<tr>{cells}</tr>")

    table_html = (
        '<div class="bm-table-wrap"><table class="bm-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)
    if len(df) > max_rows:
        st.caption(f"Showing first {max_rows} of {len(df):,} rows.")
