from __future__ import annotations

import streamlit as st

from config import APP_TITLE
from styles import apply_style
from panels import (
    render_panel_1_upload,
    render_panel_2_compression,
    render_panel_3_encoding,
    render_panel_4_experiment,
    render_panel_5_decoding,
    render_panel_6_analysis,
)


def _step_state(step_no: int) -> tuple[str, str]:
    """Return CSS class and compact state text for the top pipeline stepper."""
    checks = {
        1: bool(st.session_state.get("input_bytes")),
        2: bool(st.session_state.get("stored_bytes")),
        3: bool(st.session_state.get("dna")),
        4: bool(st.session_state.get("strand_rows")),
        5: bool(st.session_state.get("restored_info") or st.session_state.get("forced_decode_info")),
        6: bool(st.session_state.get("restored_info") or st.session_state.get("forced_decode_info")),
    }
    if checks.get(step_no):
        return "done", "Done"
    previous_done = all(checks.get(i) for i in range(1, step_no)) if step_no > 1 else True
    if previous_done:
        return "current", "Next"
    return "", "Waiting"


def _render_hero() -> None:
    st.markdown(
        """
<div class="hero-card">
  <div class="hero-title">🧬 DNA Storage Pipeline</div>
  <div class="hero-subtitle">
    A single-page workflow for compression, DNA encoding, strand preparation, decoding, and validation.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def _render_stepper() -> None:
    steps = [
        (1, "Upload"),
        (2, "Compression"),
        (3, "Encoding"),
        (4, "DNA strands"),
        (5, "Decode"),
        (6, "Analysis"),
    ]
    parts = ['<div class="pipeline-steps">']
    for n, label in steps:
        css, state = _step_state(n)
        parts.append(
            f'<div class="pipeline-step {css}">'
            f'<div><span class="step-num">{n}</span><span class="step-name">{label}</span></div>'
            f'<div class="step-state">{state}</div>'
            f'</div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_app() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🧬", layout="wide")
    apply_style()
    _render_hero()
    _render_stepper()

    render_panel_1_upload()
    render_panel_2_compression()
    render_panel_3_encoding()
    render_panel_4_experiment()
    render_panel_5_decoding()
    render_panel_6_analysis()


if __name__ == "__main__":
    render_app()
