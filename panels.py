from __future__ import annotations

import html
import io
import json
import os
import gzip
import lzma
import bz2
import zipfile
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

try:
    from PIL import Image
except Exception:
    Image = None

import dna_codec

from utils_bits_v2 import detect_magic, sha256_bytes
from config import (
    WORK_ROOT,
    IMAGE_KINDS,
    AUDIO_KINDS,
    VIDEO_KINDS,
    MAPPING_OPTIONS,
    DNA_PREVIEW_HEIGHT,
    FRAGMENT_PREVIEW_HEIGHT,
    TEXT_PREVIEW_HEIGHT,
)
from ui_helpers import (
    fmt_bytes,
    step_header,
    save_upload,
    magic_dict,
    get_domain,
    preview_file,
    download_bytes_button,
)
from compression_pipeline import (
    CompressionCandidate,
    _candidate_from_bytes,
    run_compression_benchmark,
)
from dna_mapping import encode_bytes_to_dna, blind_decode_dna, decode_dna_with_mapping, validate_container
from fragments import (
    clean_dna,
    choose_auto_strand_design,
    prepare_dna_strands,
    add_errors_to_strand_rows,
    strand_rows_to_csv,
    strand_rows_to_preview,
)
from restore_analysis import write_restored_file, image_metrics, text_similarity


def read_uploaded_text(uploaded_file) -> str:
    """Read uploaded text/DNA/CSV files robustly."""
    data = uploaded_file.getvalue()
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except Exception:
            continue
    return data.decode("utf-8", errors="ignore")


def _norm_col_name(name: str) -> str:
    return "".join(ch.lower() for ch in str(name) if ch.isalnum())


def _find_column(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    normalized = {_norm_col_name(c): c for c in df.columns}
    for cand in candidates:
        key = _norm_col_name(cand)
        if key in normalized:
            return normalized[key]
    return None


def _sort_strand_df(df: pd.DataFrame) -> pd.DataFrame:
    """Sort uploaded strand rows by No./index column when available."""
    order_col = _find_column(df, ["No.", "No", "strand_no", "strand", "index", "id"])
    if not order_col:
        return df
    out = df.copy()
    out["__strand_order__"] = pd.to_numeric(out[order_col], errors="coerce")
    return out.sort_values("__strand_order__", kind="stable").drop(columns=["__strand_order__"])


def _dna_from_column(df: pd.DataFrame, col: str) -> str:
    ordered = _sort_strand_df(df)
    return "".join(clean_dna(str(x)) for x in ordered[col].fillna(""))


def _dna_records_from_text(text: str) -> list[str]:
    """Return DNA records from FASTA or one-strand-per-line text."""
    records: list[str] = []
    current: list[str] = []
    saw_fasta_header = False

    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            saw_fasta_header = True
            if current:
                seq = clean_dna("".join(current))
                if seq:
                    records.append(seq)
                current = []
            continue

        seq = clean_dna(line)
        if not seq:
            continue

        if saw_fasta_header:
            current.append(seq)
        else:
            # Non-FASTA text: assume each non-empty line is one full strand.
            records.append(seq)

    if current:
        seq = clean_dna("".join(current))
        if seq:
            records.append(seq)

    if not records:
        seq = clean_dna(text)
        if seq:
            records.append(seq)

    return records


def _extract_payload_from_full_strand_df(
    df: pd.DataFrame,
    full_col: str,
    *,
    fbr_len: int,
    index_len: int,
    rbr_len: int,
    original_dna_len: int = 0,
    filled_nt_to_remove: int = 0,
) -> tuple[str, int, int]:
    """
    Extract payload region from full strands:
        full = FBR + index + payload_or_payload_plus_filler + RBR

    The extracted payload region may include filler at the end of the final strand.
    It is removed using either original_dna_len or filled_nt_to_remove.
    Returns: (dna, payload_region_nt_before_trim, removed_nt)
    """
    ordered = _sort_strand_df(df)
    payload_regions: list[str] = []

    left_cut = max(0, int(fbr_len) + int(index_len))
    right_cut = max(0, int(rbr_len))

    for value in ordered[full_col].fillna("").tolist():
        seq = clean_dna(str(value))
        if not seq:
            continue
        end = len(seq) - right_cut if right_cut > 0 else len(seq)
        if end < left_cut:
            continue
        payload_regions.append(seq[left_cut:end])

    dna_joined = "".join(payload_regions)
    before_trim_len = len(dna_joined)
    removed = 0

    if original_dna_len and original_dna_len > 0:
        original_dna_len = min(int(original_dna_len), len(dna_joined))
        removed = len(dna_joined) - original_dna_len
        dna_joined = dna_joined[:original_dna_len]
    elif filled_nt_to_remove and filled_nt_to_remove > 0:
        trim = min(int(filled_nt_to_remove), len(dna_joined))
        removed = trim
        dna_joined = dna_joined[:-trim] if trim else dna_joined

    return dna_joined, before_trim_len, removed


def _decode_with_manual_mapping(dna_text: str, mapping_name: str) -> tuple[dict, pd.DataFrame]:
    """Decode using one selected mapping instead of blind auto-detection."""
    data, bits, meta = decode_dna_with_mapping(dna_text, mapping_name)
    m = detect_magic(data)
    status = "Decoded"
    note = "Manual mapping was used."
    confidence = 0.0
    ext = "—"
    magic = "—"
    score = 1.0 if data else 0.0

    if m:
        magic = m.kind
        ext = m.ext
        confidence = float(m.confidence)
        ok, note = validate_container(data, m.kind)
        status = "Valid" if ok else "Weak"
        score += 10.0 * confidence + (5.0 if ok else -2.0)
    else:
        note = "No recognizable file/container signature; restored output will be saved as .bin."

    row = {
        "Mapping": mapping_name,
        "Status": status,
        "Magic": magic,
        "Ext": ext,
        "Confidence": confidence,
        "Bytes": len(data),
        "Score": score,
        "Note": note,
    }
    best = {
        "mapping": mapping_name,
        "data": data,
        "bits": bits,
        "meta": meta,
        "magic": m,
        "score": score,
        "row": row,
    }
    return best, pd.DataFrame([row])



def _clean_extension(ext: str, default: str = ".bin") -> str:
    """Return a safe file extension beginning with a dot."""
    ext = str(ext or "").strip().lower()
    if not ext:
        return default
    if not ext.startswith("."):
        ext = "." + ext
    allowed = "abcdefghijklmnopqrstuvwxyz0123456789."
    ext = "".join(ch for ch in ext if ch in allowed)
    if ext in {"", "."}:
        return default
    return ext[:16]


def _candidate_extension_default() -> str:
    cand = st.session_state.get("selected_candidate")
    ext = getattr(cand, "ext", None) if cand is not None else None
    if ext:
        return _clean_extension(ext)
    input_path = st.session_state.get("input_path")
    if input_path:
        suffix = Path(str(input_path)).suffix
        if suffix:
            return _clean_extension(suffix)
    return ".bin"


def _extension_options() -> list[str]:
    """Extensions shown in the small force-output tool."""
    opts = [
        _candidate_extension_default(),
        ".bin", ".txt", ".csv", ".json",
        ".gz", ".zip", ".bz2", ".xz",
        ".png", ".jpg", ".jpeg", ".webp",
        ".pdf",
        ".wav", ".mp3", ".flac", ".ogg", ".m4a",
        ".mp4", ".webm", ".mkv",
    ]
    seen = set()
    out = []
    for ext in opts:
        ext = _clean_extension(ext)
        if ext not in seen:
            seen.add(ext)
            out.append(ext)
    return out


def _extension_expected_kinds(extension: str) -> tuple[set[str], str]:
    """Return magic kinds expected for a selected extension and a readable label."""
    ext = _clean_extension(extension)
    mapping = {
        ".txt": ({"text"}, "text"),
        ".csv": ({"text"}, "CSV/text"),
        ".json": ({"text"}, "JSON/text"),
        ".gz": ({"gzip"}, "GZIP"),
        ".zip": ({"zip"}, "ZIP"),
        ".bz2": ({"bz2"}, "BZ2"),
        ".xz": ({"xz"}, "XZ"),
        ".png": ({"png"}, "PNG"),
        ".jpg": ({"jpeg"}, "JPEG"),
        ".jpeg": ({"jpeg"}, "JPEG"),
        ".webp": ({"webp"}, "WebP"),
        ".pdf": ({"pdf"}, "PDF"),
        ".wav": ({"wav"}, "WAV audio"),
        ".mp3": ({"mp3"}, "MP3 audio"),
        ".flac": ({"flac"}, "FLAC audio"),
        ".ogg": ({"ogg", "opus_ogg"}, "OGG/Opus audio"),
        ".m4a": ({"mp4"}, "M4A/MP4 audio"),
        ".mp4": ({"mp4"}, "MP4 video"),
        ".webm": ({"mkv_webm"}, "WebM video"),
        ".mkv": ({"mkv_webm"}, "MKV/WebM video"),
        ".bin": (set(), "raw binary"),
    }
    return mapping.get(ext, (set(), ext.upper().lstrip(".")))


def _extension_match_message(extension: str, magic_kind: str, valid_container: bool) -> tuple[bool, str]:
    """Return whether decoded content matches the selected extension and a clear message."""
    ext = _clean_extension(extension)
    if ext == ".bin":
        return True, "Raw binary output."

    expected_kinds, label = _extension_expected_kinds(ext)
    detected = str(magic_kind or "unknown")
    if expected_kinds and detected in expected_kinds and valid_container:
        return True, f"Selected extension is {ext}, and decoded content is valid {label}."
    if expected_kinds and detected in expected_kinds and not valid_container:
        return False, f"Selected extension is {ext}, but decoded content failed {label} validation."
    if detected and detected != "unknown":
        return False, f"Selected extension is {ext}, but decoded content is detected as {detected}, not valid {label}."
    return False, f"Selected extension is {ext}, but decoded content has no valid {label} signature."


def _default_decode_mapping(manual_mapping: Optional[str] = None) -> str:
    if manual_mapping in MAPPING_OPTIONS:
        return str(manual_mapping)
    enc_mapping = st.session_state.get("encoding_mapping")
    if enc_mapping in MAPPING_OPTIONS:
        return str(enc_mapping)
    return MAPPING_OPTIONS[0]


def _write_forced_decoded_file(
    dna_text: str,
    mapping_name: str,
    extension: str,
    *,
    reason: str = "",
) -> dict:
    """
    Decode DNA with one selected mapping and write two outputs:
      1) raw .bin
      2) the same decoded bytes saved with the selected extension

    This does not convert the file type. It only saves decoded bytes with the chosen extension.
    """
    mapping_name = mapping_name if mapping_name in MAPPING_OPTIONS else MAPPING_OPTIONS[0]
    extension = _clean_extension(extension)
    data, bits, meta = decode_dna_with_mapping(dna_text, mapping_name)

    out_dir = WORK_ROOT / "decode_output" / uuid.uuid4().hex
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"decoded_raw_{mapping_name}.bin"
    forced_path = out_dir / f"decoded_output_{mapping_name}{extension}"
    raw_path.write_bytes(data)
    forced_path.write_bytes(data)

    m = detect_magic(data)
    ok = False
    note = "No valid file signature was detected."
    if m:
        ok, validate_note = validate_container(data, m.kind)
        note = validate_note

    ext_match, ext_message = _extension_match_message(extension, m.kind if m else "unknown", bool(ok))

    return {
        "mapping": mapping_name,
        "extension": extension,
        "raw_path": str(raw_path),
        "forced_path": str(forced_path),
        "size_bytes": len(data),
        "bits_len": len(bits),
        "meta": meta,
        "magic_kind": m.kind if m else "unknown",
        "magic_ext": m.ext if m else "—",
        "valid_signature": bool(m),
        "valid_container": bool(ok),
        "extension_match": bool(ext_match),
        "extension_message": ext_message,
        "note": note,
        "reason": reason,
    }


def _force_output_table(info: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Mapping": info.get("mapping", "—"),
            "Status": "Output file",
            "Magic": info.get("magic_kind", "unknown"),
            "Ext": info.get("extension", ".bin"),
            "Bytes": info.get("size_bytes", 0),
            "Note": info.get("reason") or info.get("note") or "Decoded bytes were saved with the selected extension.",
        }
    ])


def render_panel_1_upload() -> None:
    with st.container(border=True):
        step_header(1, "Upload")
        left, right = st.columns(2, gap="large")

        with left:
            st.markdown("### Upload")
            uploaded = st.file_uploader("Upload file", type=None, key="upload_input_file")
            if uploaded is not None:
                path, data = save_upload(uploaded)
                st.session_state["input_path"] = path
                st.session_state["input_bytes"] = data
                st.session_state["input_name"] = os.path.basename(path)
                #st.success("File loaded.")

        with right:
            st.markdown("### Information")
            path = st.session_state.get("input_path")
            data = st.session_state.get("input_bytes")
            if path and data:
                m = magic_dict(data)
                domain = get_domain(path, data)
                c1, c2, c3 = st.columns(3)
                c1.metric("Type", domain)
                c2.metric("File extension", m["kind"])
                c3.metric("Size", fmt_bytes(len(data)))
                #c1, c2, c3 = st.columns(3)
                #c1.metric("Extension", m["ext"])
                #c2.metric("MIME", m["mime"][:24] + ("..." if len(m["mime"]) > 24 else ""))
                #c3.metric("Confidence", f"{float(m['confidence']):.2f}")

                if Image is not None and domain == "image":
                    try:
                        img = Image.open(io.BytesIO(data))
                        st.caption(f"Image size: {img.size[0]} × {img.size[1]} px ")
                    except Exception:
                        pass

                preview_file(path, "Input preview")
            else:
                st.info("Upload a file to start.")


def _safe_method_name(method: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(method or "method"))


def _write_selected_candidate_file(cand: CompressionCandidate, folder_name: str = "compression_selected") -> str:
    run_dir = WORK_ROOT / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / f"selected_{_safe_method_name(cand.method)}{cand.ext or '.bin'}"
    out_path.write_bytes(cand.data)
    return str(out_path)


def _select_compression_candidate(cand: CompressionCandidate, candidates: list[CompressionCandidate]) -> CompressionCandidate:
    """Render compressor selector and update session state if user selects another candidate."""
    if not candidates:
        return cand

    labels = [
        f"{c.method} — {c.kind} — {fmt_bytes(c.size_bytes)} — {c.estimated_dna_nt:,} nt"
        for c in candidates
    ]
    current_idx = 0
    for i, c in enumerate(candidates):
        if c.method == cand.method and c.size_bytes == cand.size_bytes:
            current_idx = i
            break

    selected_idx = st.selectbox(
        "Select compressor",
        list(range(len(candidates))),
        index=current_idx,
        format_func=lambda i: labels[i],
        key="selected_compressor_idx",
    )
    selected_candidate = candidates[int(selected_idx)]
    if selected_candidate.method != cand.method or selected_candidate.size_bytes != cand.size_bytes:
        out_path = _write_selected_candidate_file(selected_candidate)
        st.session_state["selected_candidate"] = selected_candidate
        st.session_state["stored_bytes"] = selected_candidate.data
        st.session_state["stored_file_path"] = out_path
        return selected_candidate
    return cand


def _extract_inner_bytes_for_preview(data: bytes, kind: str) -> tuple[bytes | None, str]:
    """Return inner/original-like bytes when a compression candidate is a wrapper container."""
    try:
        if kind == "gzip":
            return gzip.decompress(data), "gunzip"
        if kind == "xz":
            return lzma.decompress(data, format=lzma.FORMAT_XZ), "unxz"
        if kind == "bz2":
            return bz2.decompress(data), "bunzip2"
        if kind == "zip" or kind in {"docx", "pptx", "xlsx", "epub"}:
            with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                members = [m for m in zf.namelist() if not m.endswith("/")]
                if not members:
                    return None, "zip-empty"
                return zf.read(members[0]), f"zip:{members[0]}"
    except Exception:
        return None, "not-extracted"
    return None, "direct"


def _write_preview_candidate_file(cand: CompressionCandidate, original_name: str = "preview") -> str:
    """Write direct compressed bytes or extracted wrapper contents for before/after preview and quality checks."""
    data = cand.data
    kind = cand.kind
    extracted, source = _extract_inner_bytes_for_preview(data, kind)
    preview_data = extracted if extracted is not None else data
    m = detect_magic(preview_data)
    ext = m.ext if m else (cand.ext or Path(original_name).suffix or ".bin")
    run_dir = WORK_ROOT / "compression_preview"
    run_dir.mkdir(parents=True, exist_ok=True)
    token = sha256_bytes(preview_data)[:12]
    path = run_dir / f"after_{_safe_method_name(cand.method)}_{token}{ext}"
    path.write_bytes(preview_data)
    return str(path)


def _render_compression_quality_metrics(input_path: str, after_path: str, cand: CompressionCandidate) -> None:
    """Show quality/check metrics for the selected compressed representation."""
    if not input_path or not os.path.exists(input_path) or not after_path or not os.path.exists(after_path):
        return

    input_bytes = Path(input_path).read_bytes()
    domain = get_domain(input_path, input_bytes)
    st.markdown("#### Quality check")

    if domain == "image" and Image is not None:
        metrics = image_metrics(input_path, after_path)
        if metrics.get("ok"):
            c1, c2 = st.columns(2)
            c1.metric("PSNR", f"{metrics['psnr']:.2f} dB")
            c2.metric("SSIM", f"{metrics['ssim']:.4f}")
        else:
            st.info(f"Image check unavailable: {metrics.get('reason', 'not supported')}")
        return

    if domain == "text":
        metrics = text_similarity(input_path, after_path)
        if metrics.get("ok"):
            c1, c2 = st.columns(2)
            c1.metric("Exact text", "Passed" if metrics.get("exact") else "Failed")
            c2.metric("Similarity", f"{metrics.get('char_position_accuracy', 0):.4f}")
        else:
            # Fall back to byte check if the compressed form is not directly text-previewable.
            same = sha256_bytes(input_bytes) == sha256_bytes(Path(after_path).read_bytes())
            st.metric("Bit-to-bit", "Same" if same else "Different")
        return

    if domain == "audio":
        _render_audio_validation(input_path, after_path)
        return

    if domain == "video":
        _render_video_validation(input_path, after_path)
        return

    after_bytes = Path(after_path).read_bytes()
    same = sha256_bytes(input_bytes) == sha256_bytes(after_bytes)
    c1, c2 = st.columns(2)
    c1.metric("Bit-to-bit", "Same" if same else "Different")
    c2.metric("Output size", fmt_bytes(len(after_bytes)))


def render_panel_2_compression() -> None:
    with st.container(border=True):
        step_header(2, "Compression")
        top_left, top_right = st.columns(2, gap="large")

        with top_left:
            st.markdown("### Settings")
            mode = st.radio(
                " ",
                ["Non-compression", "Compression"],
                horizontal=True,
                key="storage_mode",
            )
            quality_mode = "Lossy"
            run = st.button("Run", type="primary", use_container_width=True, key="btn_run_compression")

            if run:
                path = st.session_state.get("input_path")
                raw = st.session_state.get("input_bytes")
                if not path or raw is None:
                    st.error("Upload a file first.")
                else:
                    run_dir = WORK_ROOT / "compression" / uuid.uuid4().hex
                    run_dir.mkdir(parents=True, exist_ok=True)

                    if mode == "Non-compression":
                        stored_bytes = raw
                        m = detect_magic(raw)
                        ext = m.ext if m else Path(path).suffix or ".bin"
                        out_name = "noncompressed_input" + ext
                        out_path = run_dir / out_name
                        out_path.write_bytes(stored_bytes)
                        cand = _candidate_from_bytes("non_compression_original_bytes", stored_bytes, len(raw), lossy=False)
                        if cand is None:
                            cand = CompressionCandidate(
                                rank=1,
                                method="non_compression_original_bytes",
                                data=stored_bytes,
                                ext=ext,
                                kind=m.kind if m else "unknown",
                                mime=m.mime if m else "application/octet-stream",
                                lossy=False,
                                size_bytes=len(stored_bytes),
                                compression_ratio=1.0,
                                saving_pct=0.0,
                                estimated_dna_nt=len(stored_bytes) * 4,
                                note="No magic detected; exact byte recovery still possible if mapping is known.",
                            )
                        st.session_state["compression_candidates"] = [cand]
                        st.session_state["selected_candidate"] = cand
                        st.session_state["stored_bytes"] = stored_bytes
                        st.session_state["stored_file_path"] = str(out_path)
                        st.session_state["stored_mode"] = mode
                    else:
                        with st.spinner("Running compression benchmark..."):
                            best, all_candidates = run_compression_benchmark(path, raw, quality_mode=quality_mode)
                            out_path = run_dir / f"selected_{best.method}{best.ext}"
                            out_path.write_bytes(best.data)
                        st.session_state["compression_candidates"] = all_candidates
                        st.session_state["selected_candidate"] = best
                        st.session_state["stored_bytes"] = best.data
                        st.session_state["stored_file_path"] = str(out_path)
                        st.session_state["stored_mode"] = mode

        with top_right:
            st.markdown("### Result")
            cand: Optional[CompressionCandidate] = st.session_state.get("selected_candidate")
            if cand:
                candidates = st.session_state.get("compression_candidates", []) or []
                cand = _select_compression_candidate(cand, candidates)

                c1, c2, c3 = st.columns(3)
                c1.metric("Method", cand.method)
                c2.metric("File extension", cand.kind)
                c3.metric("Size", fmt_bytes(cand.size_bytes))
                c1, c2 = st.columns(2)
                c1.metric("Compression ratio", f"{cand.compression_ratio:.2f}")
                c2.metric("DNA length", f"{cand.estimated_dna_nt:,} nt")

                stored_bytes = st.session_state.get("stored_bytes")
                if stored_bytes:
                    download_bytes_button(
                        "Download selected file",
                        stored_bytes,
                        f"Compressed_{cand.method}{cand.ext}",
                        mime=cand.mime,
                    )
            else:
                st.info("Run compression first.")

        cand = st.session_state.get("selected_candidate")
        input_path = st.session_state.get("input_path")
        if cand and input_path:
            st.markdown("---")
            bottom_left, bottom_right = st.columns([1.05, 1.25], gap="large")

            with bottom_left:
                st.markdown("### Methods")
                rows = [c.public_row() for c in st.session_state.get("compression_candidates", [])]
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No method table available.")

            with bottom_right:
                st.markdown("### File preview")
                after_path = _write_preview_candidate_file(cand, st.session_state.get("input_name", "preview"))
                p1, p2 = st.columns(2, gap="medium")
                with p1:
                    _preview_file_with_unique_text_key(input_path, "Before compression", "compression_before")
                with p2:
                    _preview_file_with_unique_text_key(after_path, "After compression", "compression_after")
                _render_compression_quality_metrics(input_path, after_path, cand)

def render_panel_3_encoding() -> None:
    with st.container(border=True):
        step_header(3, "Encoding")
        left, right = st.columns(2, gap="large")

        with left:
            #st.markdown("### Bits → DNA")
            mapping = st.radio(
                "DNA design method",
                MAPPING_OPTIONS,
                horizontal=False,
                key="encoding_mapping",
            )
            #st.caption("Fixed settings: init_dimer=TA, whiten=False, prepend_one=True.")
            run = st.button("Run", type="primary", use_container_width=True, key="btn_run_encoding")

            if run:
                stored_bytes = st.session_state.get("stored_bytes")
                if not stored_bytes:
                    st.error("Run Panel 2 first.")
                else:
                    with st.spinner("Encoding bytes to DNA..."):
                        dna, bits, meta = encode_bytes_to_dna(stored_bytes, mapping)
                    st.session_state["bits"] = bits
                    st.session_state["dna"] = dna
                    st.session_state["encoding_meta"] = meta
                    #st.success("DNA encoding completed.")

        with right:
            st.markdown("### DNA")
            dna = st.session_state.get("dna", "")
            bits = st.session_state.get("bits", "")
            if dna:
                hp = dna_codec.homopolymer_stats(dna)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("DNA length", f"{len(dna):,} nt")
                c2.metric("GC content", f"{dna_codec.gc_content(dna):.4f}")
                c3.metric("Longest homopolymer", f"{hp.get('longest', 0)} nt")
                c4.metric("Homopolymer count", f"{hp.get('count_ge2', 0):,}")
                st.text_area("DNA preview", value=dna[:1000], height=DNA_PREVIEW_HEIGHT)
                download_bytes_button("Download binary string", bits.encode("utf-8"), "encoded_bits.txt", "text/plain")
                download_bytes_button("Download DNA string", dna.encode("utf-8"), "encoded_sequence.dna", "text/plain")
            else:
                st.info("Run encoding first.")


def _safe_int(value, default: int = 0) -> int:
    try:
        if value is None:
            return default
        if pd.isna(value):
            return default
        return int(float(str(value).strip()))
    except Exception:
        return default


def _segment_html(label: str, seq: str, css_class: str) -> str:
    seq = clean_dna(seq)
    shown = seq if seq else "none"
    return (
        f"<span class='seg {css_class}' title='{html.escape(label)}'>"
        f"<b>{html.escape(label)}</b><br>"
        f"<code>{html.escape(shown)}</code>"
        f"</span>"
    )


def _colored_strand_html(row: dict) -> str:
    fbr = clean_dna(row.get("FBR", ""))
    idx = clean_dna(row.get("Strand index", ""))
    payload = clean_dna(row.get("Payload", ""))
    filler = clean_dna(row.get("Filler", ""))
    rbr = clean_dna(row.get("RBR", ""))
    full = clean_dna(row.get("Full strand", fbr + idx + payload + filler + rbr))

    header = (
        f"FBR({len(fbr)}) + "
        f"Index({idx if idx else 'none'}) + "
        f"Payload({len(payload)}) + "
        f"Filler({len(filler)}) + "
        f"RBR({len(rbr)}) = Total({len(full)})"
    )

    html_block = f"""
<style>
.strand-card {{
    border: 1px solid rgba(90,125,156,0.20);
    border-radius: 14px;
    padding: 0.85rem 0.95rem;
    background: rgba(255,255,255,0.76);
    margin-top: 0.4rem;
}}
.strand-title {{
    font-weight: 750;
    margin-bottom: 0.55rem;
    color: #0f172a;
}}
.strand-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.38rem;
    align-items: stretch;
}}
.seg {{
    display: inline-block;
    border-radius: 10px;
    padding: 0.42rem 0.5rem;
    border: 1px solid rgba(15,23,42,0.10);
    max-width: 100%;
}}
.seg code {{
    white-space: pre-wrap;
    word-break: break-all;
    font-size: 12.5px;
    line-height: 1.35;
}}
.seg-fbr {{ background: #dbeafe; }}
.seg-index {{ background: #ede9fe; }}
.seg-payload {{ background: #f8fafc; }}
.seg-filler {{ background: #fef3c7; }}
.seg-rbr {{ background: #dcfce7; }}
.plus {{ font-weight: 800; align-self: center; color: #475569; }}
.legend-dot {{ display:inline-block; width:10px; height:10px; border-radius:99px; margin-right:4px; border:1px solid rgba(0,0,0,0.12); }}
</style>
<div class="strand-card">
  <div class="strand-title">{html.escape(header)}</div>
  <div class="strand-row">
    {_segment_html('FBR', fbr, 'seg-fbr')}
    <span class="plus">+</span>
    {_segment_html('Index', idx, 'seg-index')}
    <span class="plus">+</span>
    {_segment_html('Payload', payload, 'seg-payload')}
    <span class="plus">+</span>
    {_segment_html('Filler', filler, 'seg-filler')}
    <span class="plus">+</span>
    {_segment_html('RBR', rbr, 'seg-rbr')}
  </div>
</div>
"""
    return html_block




def _diff_html_pair(original: str, errored: str) -> tuple[str, str, dict]:
    """
    Build HTML for substitute-only DNA comparison.

    Substitute keeps the same sequence length. Therefore the preview compares base-by-base
    and never inserts gap/deletion markers such as ∅.
    """
    original = clean_dna(original)
    errored = clean_dna(errored)

    original_parts: list[str] = []
    errored_parts: list[str] = []
    counts = {"substitution": 0, "insertion": 0, "deletion": 0}

    n = min(len(original), len(errored))
    for i in range(n):
        a = original[i]
        b = errored[i]
        if a == b:
            original_parts.append(html.escape(a))
            errored_parts.append(html.escape(b))
        else:
            counts["substitution"] += 1
            original_parts.append(f"<span class='diff-orig-sub'>{html.escape(a)}</span>")
            errored_parts.append(f"<span class='diff-sub'>{html.escape(b)}</span>")

    # This should not happen in substitute-only mode. If it does, show the extra sequence
    # without gap markers, so users do not confuse it with a deletion symbol.
    if len(original) > n:
        original_parts.append(f"<span class='diff-orig-sub'>{html.escape(original[n:])}</span>")
    if len(errored) > n:
        errored_parts.append(f"<span class='diff-sub'>{html.escape(errored[n:])}</span>")

    return "".join(original_parts), "".join(errored_parts), counts

def _diff_sequence_card_html(title: str, original: str, errored: str) -> str:
    original = clean_dna(original)
    errored = clean_dna(errored)
    orig_html, err_html, counts = _diff_html_pair(original, errored)
    total = counts["substitution"] + counts["insertion"] + counts["deletion"]

    return f"""
<style>
.diff-card {{
    border: 1px solid rgba(90,125,156,0.20);
    border-radius: 14px;
    padding: 0.85rem 0.95rem;
    background: rgba(255,255,255,0.78);
    margin-top: 0.55rem;
}}
.diff-title {{
    font-weight: 760;
    margin-bottom: 0.45rem;
    color: #0f172a;
}}
.diff-meta {{
    color: #475569;
    font-size: 13px;
    margin-bottom: 0.45rem;
}}
.diff-line-label {{
    font-weight: 720;
    color: #334155;
    margin-top: 0.5rem;
}}
.diff-seq {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    white-space: pre-wrap;
    word-break: break-all;
    line-height: 1.45;
    font-size: 12.5px;
    background: #f8fafc;
    border: 1px solid rgba(15,23,42,0.08);
    border-radius: 10px;
    padding: 0.55rem;
}}
.diff-sub, .diff-orig-sub {{
    background: #fecaca;
    color: #7f1d1d;
    border-radius: 4px;
    padding: 0 1px;
    font-weight: 760;
}}
.diff-ins {{
    background: #fed7aa;
    color: #7c2d12;
    border-radius: 4px;
    padding: 0 1px;
    font-weight: 760;
}}
.diff-del, .diff-orig-del {{
    background: #ddd6fe;
    color: #4c1d95;
    border-radius: 4px;
    padding: 0 1px;
    font-weight: 760;
}}
.diff-gap {{
    background: #e2e8f0;
    color: #64748b;
    border-radius: 4px;
    padding: 0 1px;
}}
.diff-legend span {{
    display:inline-block;
    margin-right: 0.65rem;
    font-size: 13px;
}}
</style>
<div class="diff-card">
  <div class="diff-title">{html.escape(title)}</div>
  <div class="diff-meta">
    Original length: {len(original):,} nt &nbsp;|&nbsp;
    Substitute length: {len(errored):,} nt &nbsp;|&nbsp;
    Marked events: {total:,}
  </div>
  <div class="diff-legend">
    <span><b class="diff-sub">A</b> substitute</span>
  </div>
  <div class="diff-line-label">Original</div>
  <div class="diff-seq">{orig_html if orig_html else '∅'}</div>
  <div class="diff-line-label">Substitute</div>
  <div class="diff-seq">{err_html if err_html else '∅'}</div>
</div>
"""


def _segment_diff_html(label: str, original: str, errored: str, css_class: str) -> str:
    original = clean_dna(original)
    errored = clean_dna(errored)
    _, err_html, _ = _diff_html_pair(original, errored)
    shown = err_html if err_html else "∅"
    return (
        f"<span class='seg {css_class}' title='{html.escape(label)}'>"
        f"<b>{html.escape(label)}</b><br>"
        f"<code>{shown}</code>"
        f"</span>"
    )


def _full_strand_preview_original_error_html(row: dict) -> str:
    """One combined preview for original full strand and error-added full strand."""
    fbr = clean_dna(row.get("FBR", ""))
    idx = clean_dna(row.get("Strand index", ""))
    payload = clean_dna(row.get("Payload", ""))
    err_payload = clean_dna(row.get("Substitute payload", ""))
    filler = clean_dna(row.get("Filler", ""))
    rbr = clean_dna(row.get("RBR", ""))

    if not err_payload:
        return ""

    original_full = clean_dna(row.get("Full strand", fbr + idx + payload + filler + rbr))
    error_full = clean_dna(row.get("Substitute full strand", fbr + idx + err_payload + filler + rbr))
    changed = row.get("Substitute count", row.get("Error count", "0"))

    header = (
        f"Original: FBR({len(fbr)}) + Index({idx if idx else 'none'}) + "
        f"Payload({len(payload)}) + Filler({len(filler)}) + RBR({len(rbr)}) = Total({len(original_full)})"
    )
    error_header = (
        f"Error adding: FBR({len(fbr)}) + Index({idx if idx else 'none'}) + "
        f"Payload({len(err_payload)}) + Filler({len(filler)}) + RBR({len(rbr)}) = Total({len(error_full)})"
    )

    payload_original_html, payload_error_html, counts = _diff_html_pair(payload, err_payload)
    marked = counts.get("substitution", 0)
    if str(changed).isdigit():
        marked = int(changed)

    def original_payload_segment() -> str:
        shown = payload_original_html if payload_original_html else "none"
        return (
            "<span class='seg seg-payload' title='Payload'>"
            "<b>Payload</b><br>"
            f"<code>{shown}</code>"
            "</span>"
        )

    def error_payload_segment() -> str:
        shown = payload_error_html if payload_error_html else "none"
        return (
            "<span class='seg seg-payload' title='Payload with substitute'>"
            "<b>Payload</b><br>"
            f"<code>{shown}</code>"
            "</span>"
        )

    return f"""
<style>
.err-card {{
    border: 1px solid rgba(90,125,156,0.20);
    border-radius: 14px;
    padding: 0.85rem 0.95rem;
    background: rgba(255,255,255,0.78);
    margin-top: 0.55rem;
}}
.err-title {{ font-weight: 760; margin-bottom: 0.35rem; color: #0f172a; }}
.err-note {{ color: #64748b; font-size: 13px; margin: 0.35rem 0 0.45rem; }}
.err-subtitle {{ font-weight: 720; color: #334155; margin-top: 0.55rem; }}
.diff-sub, .diff-orig-sub {{
    background: #fecaca;
    color: #7f1d1d;
    border-radius: 4px;
    padding: 0 1px;
    font-weight: 760;
}}
</style>
<div class="err-card">
  <div class="err-title">Full strand preview (Original / Error adding)</div>
  <div class="err-note">Changed bases: {marked:,}</div>

  <div class="err-subtitle">Original</div>
  <div class="err-note">{html.escape(header)}</div>
  <div class="strand-row">
    {_segment_html('FBR', fbr, 'seg-fbr')}
    <span class="plus">+</span>
    {_segment_html('Index', idx, 'seg-index')}
    <span class="plus">+</span>
    {original_payload_segment()}
    <span class="plus">+</span>
    {_segment_html('Filler', filler, 'seg-filler')}
    <span class="plus">+</span>
    {_segment_html('RBR', rbr, 'seg-rbr')}
  </div>

  <div class="err-subtitle">Error adding</div>
  <div class="err-note">{html.escape(error_header)}</div>
  <div class="strand-row">
    {_segment_html('FBR', fbr, 'seg-fbr')}
    <span class="plus">+</span>
    {_segment_html('Index', idx, 'seg-index')}
    <span class="plus">+</span>
    {error_payload_segment()}
    <span class="plus">+</span>
    {_segment_html('Filler', filler, 'seg-filler')}
    <span class="plus">+</span>
    {_segment_html('RBR', rbr, 'seg-rbr')}
  </div>
</div>
"""


def _errored_sequence_preview_html(row: dict) -> str:
    return _full_strand_preview_original_error_html(row)

def _strand_summary_dataframe(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    out = pd.DataFrame()
    out["No."] = df.get("No.", "")
    if "Total length" in df.columns:
        out["Length"] = df["Total length"]
    if "Payload length" in df.columns:
        out["Payload"] = df["Payload length"]
    if "Filler length" in df.columns:
        out["Filler"] = df["Filler length"]
    if "GC full" in df.columns:
        out["GC content"] = df["GC full"]
    if "HP count >=2 full" in df.columns:
        out["Homopolymer count"] = df["HP count >=2 full"]
    if "Substitute count" in df.columns:
        out["Substitute"] = df["Substitute count"]
    elif "Changed bases" in df.columns:
        out["Substitute"] = df["Changed bases"]
    elif "Error count" in df.columns:
        out["Substitute"] = df["Error count"]
    return out


def _mean_float(values) -> float:
    nums = []
    for v in values:
        try:
            if pd.isna(v):
                continue
            nums.append(float(v))
        except Exception:
            pass
    return sum(nums) / len(nums) if nums else 0.0


def _extract_payload_from_full_strand_df_v2(
    df: pd.DataFrame,
    full_col: str,
    *,
    fbr_len: int,
    index_len: int,
    rbr_len: int,
    original_dna_len: int = 0,
    filled_nt_to_remove: int = 0,
    use_row_payload_or_filler_lengths: bool = True,
    substitute_full_strand: bool = False,
) -> tuple[str, int, int, str]:
    """
    Extract payload from full-strand rows.

    Clean full strand:
        FBR + Index + Payload + Filler + RBR
    Substitute full strand is approximate unless the error was applied to payload only.
    If Filler length is present, the parser removes filler from each row before global trimming.
    """
    ordered = _sort_strand_df(df)
    payload_len_col = _find_column(ordered, ["Payload length", "Payload_len", "payload_length"])
    filler_len_col = _find_column(ordered, ["Filler length", "Filler_len", "filler_length"])

    left_cut = max(0, int(fbr_len) + int(index_len))
    right_cut = max(0, int(rbr_len))
    payload_regions: list[str] = []
    removed_by_row = 0
    used_rule = "fixed cuts only"

    for _, row in ordered.iterrows():
        seq = clean_dna(str(row.get(full_col, "")))
        if not seq:
            continue
        end = len(seq) - right_cut if right_cut > 0 else len(seq)
        if end < left_cut:
            continue
        region = seq[left_cut:end]
        before = len(region)

        if use_row_payload_or_filler_lengths:
            filler_len = _safe_int(row.get(filler_len_col), -1) if filler_len_col else -1
            payload_len = _safe_int(row.get(payload_len_col), -1) if payload_len_col else -1

            if filler_len >= 0 and filler_len <= len(region):
                region = region[: len(region) - filler_len] if filler_len else region
                used_rule = "removed per-row Filler length"
            elif (not substitute_full_strand) and payload_len >= 0 and payload_len <= len(region):
                region = region[:payload_len]
                used_rule = "used per-row Payload length"

        removed_by_row += max(0, before - len(region))
        payload_regions.append(region)

    dna_joined = "".join(payload_regions)
    before_trim_len = len(dna_joined)
    removed_global = 0

    if original_dna_len and original_dna_len > 0:
        target = min(int(original_dna_len), len(dna_joined))
        removed_global = len(dna_joined) - target
        dna_joined = dna_joined[:target]
        used_rule += " + trimmed to Original DNA length"
    elif filled_nt_to_remove and filled_nt_to_remove > 0:
        trim = min(int(filled_nt_to_remove), len(dna_joined))
        removed_global = trim
        dna_joined = dna_joined[:-trim] if trim else dna_joined
        used_rule += " + removed filled nt from end"

    return dna_joined, before_trim_len, removed_by_row + removed_global, used_rule


def _render_full_strand_parser_controls(prefix: str, default_original_len: int = 0):
    st.markdown("#### Full-strand parser")
    st.caption(
        "Use this only when the file contains full strands. The parser removes FBR, Index, RBR, "
        "then removes filler using per-row Filler/Payload length if available, or by global trimming."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        fbr_len = st.number_input("FBR length", min_value=0, max_value=80, value=20, step=1, key=f"{prefix}_fbr_len")
    with c2:
        index_len = st.number_input("Index length", min_value=0, max_value=40, value=8, step=1, key=f"{prefix}_index_len")
    with c3:
        rbr_len = st.number_input("RBR length", min_value=0, max_value=80, value=21, step=1, key=f"{prefix}_rbr_len")

    use_row_lengths = st.checkbox(
        "Use per-row Payload/Filler length columns when available",
        value=True,
        key=f"{prefix}_use_row_lengths",
    )
    original_dna_len = st.number_input(
        "Original DNA length before filler, if known",
        min_value=0,
        value=int(default_original_len or 0),
        step=1,
        key=f"{prefix}_original_dna_len",
    )
    filled_nt_to_remove = st.number_input(
        "Filled nt to remove from the joined DNA end, if original length is unknown",
        min_value=0,
        value=0,
        step=1,
        key=f"{prefix}_filled_nt_to_remove",
    )
    return int(fbr_len), int(index_len), int(rbr_len), int(original_dna_len), int(filled_nt_to_remove), bool(use_row_lengths)


def _display_error_stats_if_available(df: pd.DataFrame) -> None:
    sub_col = _find_column(df, [
        "Substitute count",
        "Changed bases",
        "Substitution count",
        "substitute_count",
        "substitution_count",
        "Error count",
        "error_count",
    ])
    if not sub_col:
        return
    total = int(pd.to_numeric(df[sub_col], errors="coerce").fillna(0).sum())
    st.markdown("#### Substitute in uploaded file")
    st.metric("Substitute", f"{total:,}")


def render_panel_4_experiment() -> None:
    with st.container(border=True):
        step_header(4, "DNA strands")

        dna = st.session_state.get("dna", "")
        top_left, top_right = st.columns(2, gap="large")

        selected_total_len = 125
        selected_payload_capacity = 0
        selected_filler_total = 0
        fixed_len = 0

        with top_left:
            st.markdown("### Design")

            design_mode = st.radio(
                "Strand length mode",
                ["Auto adjust length", "Manual total length"],
                horizontal=True,
                key="strand_design_mode",
            )

            fbr = st.text_input(
                "FBR",
                value="ACACGACGCTCTTCCGATCT",
                key="strand_fbr",
            )
            rbr = st.text_input(
                "RBR",
                value="AGATCGGAAGAGCACACGTCT",
                key="strand_rbr",
            )
            index_len = st.number_input(
                "Index length",
                min_value=0,
                max_value=40,
                value=8,
                step=1,
                key="strand_index_len",
            )

            fbr_clean = clean_dna(fbr)
            rbr_clean = clean_dna(rbr)
            fixed_len = len(fbr_clean) + int(index_len) + len(rbr_clean)
            selected_total_len = 125
            selected_payload_capacity = selected_total_len - fixed_len

            if design_mode == "Auto adjust length":
                c1, c2 = st.columns(2)
                with c1:
                    min_total = st.number_input(
                        "Min strand length",
                        min_value=40,
                        max_value=300,
                        value=120,
                        step=1,
                        key="strand_auto_min_total",
                    )
                with c2:
                    max_total = st.number_input(
                        "Max strand length",
                        min_value=40,
                        max_value=300,
                        value=130,
                        step=1,
                        key="strand_auto_max_total",
                    )
                try:
                    auto = choose_auto_strand_design(
                        dna_len=len(clean_dna(dna)),
                        fbr_len=len(fbr_clean),
                        rbr_len=len(rbr_clean),
                        index_len=int(index_len),
                        min_total_len=int(min_total),
                        max_total_len=int(max_total),
                    )
                    selected_total_len = int(auto["target_total_len"])
                    selected_payload_capacity = int(auto["payload_capacity"])
                    selected_filler_total = int(auto["filler_total"])
                    st.success(f"Strand length {selected_total_len} nt; payload {selected_payload_capacity} nt.")
                except Exception as e:
                    st.error(str(e))
                    selected_total_len = int(min_total)
                    selected_payload_capacity = selected_total_len - fixed_len
            else:
                selected_total_len = int(st.number_input(
                    "Strand length",
                    min_value=40,
                    max_value=300,
                    value=125,
                    step=1,
                    key="strand_manual_total_len",
                ))
                selected_payload_capacity = selected_total_len - fixed_len
                if selected_payload_capacity <= 0:
                    st.error("Strand length is too short for FBR + index + RBR.")
                else:
                    import math
                    n_strands = max(1, math.ceil(len(clean_dna(dna)) / selected_payload_capacity)) if dna else 0
                    selected_filler_total = n_strands * selected_payload_capacity - len(clean_dna(dna)) if n_strands else 0
                    st.info(f"Payload {selected_payload_capacity} nt; filler {selected_filler_total} nt.")

            c1, c2, c3 = st.columns(3)
            c1.metric("Fixed parts", f"{fixed_len} nt")
            c2.metric("Payload", f"{max(0, selected_payload_capacity)} nt")
            c3.metric("Strand", f"{selected_total_len} nt")

            st.markdown("### Substitute")
            add_errors = st.checkbox("Add substitute", value=False, key="strand_add_errors")
            sub_rate = 0.0
            error_seed = 1  # internal only; hidden from UI
            if add_errors:
                sub_rate = st.number_input(
                    "Substitute rate",
                    min_value=0.0,
                    max_value=0.50,
                    value=0.001,
                    step=0.001,
                    format="%.4f",
                    key="strand_sub_rate",
                )

            run = st.button("Prepare DNA strands", type="primary", use_container_width=True, key="btn_prepare_dna_strands")

            if run:
                if not dna:
                    st.error("Run DNA encoding first.")
                elif selected_payload_capacity <= 0:
                    st.error("Invalid strand design. Payload must be greater than 0.")
                else:
                    try:
                        rows = prepare_dna_strands(
                            dna=dna,
                            fbr=fbr_clean,
                            rbr=rbr_clean,
                            index_len=int(index_len),
                            target_total_len=int(selected_total_len),
                            add_filler=True,
                        )

                        if add_errors:
                            rows = add_errors_to_strand_rows(
                                rows,
                                substitution_rate=float(sub_rate),
                                insertion_rate=0.0,
                                deletion_rate=0.0,
                                seed=int(error_seed),
                                scope="Payload only",
                                allow_indels=False,
                            )

                        csv_text = strand_rows_to_csv(rows)
                        st.session_state["strand_rows"] = rows
                        st.session_state["strand_csv"] = csv_text
                        st.session_state["strand_design"] = {
                            "mode": design_mode,
                            "target_total_len": int(selected_total_len),
                            "payload_capacity": int(selected_payload_capacity),
                            "fixed_len": int(fixed_len),
                            "original_dna_len": len(clean_dna(dna)),
                            "filler_total": int(selected_filler_total),
                            "substitute_added": bool(add_errors),
                        }
                        st.success(f"Prepared {len(rows):,} strands.")
                    except Exception as e:
                        st.error(f"Failed to prepare strands: {e}")

        with top_right:
            st.markdown("### Output")
            rows = st.session_state.get("strand_rows", [])
            csv_text = st.session_state.get("strand_csv", "")
            design = st.session_state.get("strand_design", {})

            if rows:
                df_summary = _strand_summary_dataframe(rows)
                filler_total = sum(_safe_int(r.get("Filler length", 0), 0) for r in rows)
                substitute_total = sum(_safe_int(r.get("Substitute count", r.get("Error count", 0)), 0) for r in rows)
                mean_gc = _mean_float([r.get("GC full", 0) for r in rows])
                homo_count = max((_safe_int(r.get("HP count >=2 full", 0), 0) for r in rows), default=0)

                c1, c2, c3 = st.columns(3)
                c1.metric("Strands", f"{len(rows):,}")
                c2.metric("Strand", f"{design.get('target_total_len', rows[0].get('Target total length', '—'))} nt")
                c3.metric("Payload", f"{design.get('payload_capacity', rows[0].get('Payload length', '—'))} nt")

                c1, c2, c3 = st.columns(3)
                c1.metric("GC content", f"{mean_gc:.4f}")
                c2.metric("Homopolymer count", f"{homo_count:,}")
                c3.metric("Filler", f"{filler_total:,} nt")

                c1, c2 = st.columns(2)
                c1.metric("Original DNA", f"{design.get('original_dna_len', rows[0].get('Original DNA length', '—'))} nt")
                c2.metric("Substitute", f"{substitute_total:,}")

                st.markdown("#### Strand metrics")
                st.dataframe(df_summary, use_container_width=True, hide_index=True)

                download_bytes_button(
                    "Download DNA strands CSV",
                    csv_text.encode("utf-8"),
                    "dna_strand_preparation.csv",
                    "text/csv",
                )
            else:
                st.info("Prepare DNA strands after encoding.")

        rows = st.session_state.get("strand_rows", [])
        if rows:
            st.markdown("### Complete strand preview")
            labels = [f"Strand {r.get('No.', i + 1)}" for i, r in enumerate(rows)]
            selected_label = st.selectbox("Select strand", labels, key="strand_preview_selector")
            selected_idx = labels.index(selected_label)
            selected_row = rows[selected_idx]
            st.markdown(_colored_strand_html(selected_row), unsafe_allow_html=True)

            c1, c2, c3 = st.columns(3)
            c1.metric("GC content", selected_row.get("GC full", "—"))
            c2.metric("Homopolymer count", selected_row.get("HP count >=2 full", "—"))
            c3.metric("Filler", f"{selected_row.get('Filler length', '0')} nt")

            if selected_row.get("Substitute full strand") or selected_row.get("Substitute payload"):
                st.markdown(_errored_sequence_preview_html(selected_row), unsafe_allow_html=True)

def render_panel_5_decoding() -> None:
    with st.container(border=True):
        step_header(5, "Decode")
        left, right = st.columns(2, gap="large")

        with left:
            st.markdown("### Input")
            source = st.radio(
                "Decode source",
                [
                    "Auto from previous step",
                    "Upload file without errors",
                    "Upload file with substitute",
                ],
                horizontal=False,
                key="decode_source",
            )

            input_dna = ""
            loaded_note = ""
            decode_input_label = source
            current_encoded_len = len(st.session_state.get("dna", ""))

            if source == "Auto from previous step":
                rows = st.session_state.get("strand_rows", [])
                if rows:
                    has_errored = any(clean_dna(r.get("Substitute payload", "")) for r in rows)
                    version_options = ["Clean payload"] + (["Substitute payload"] if has_errored else [])
                    version = st.radio("Prepared-strand input", version_options, horizontal=True, key="decode_auto_payload_version")
                    if version == "Substitute payload":
                        input_dna = "".join(clean_dna(row.get("Substitute payload", "")) for row in rows)
                    else:
                        input_dna = "".join(clean_dna(row.get("Payload", "")) for row in rows)
                    loaded_note = f"Loaded {version.lower()} from {len(rows):,} prepared strands ({len(input_dna):,} nt)."
                    st.success(loaded_note)
                else:
                    input_dna = st.session_state.get("dna", "")
                    if input_dna:
                        loaded_note = f"Loaded DNA directly from Encoding ({len(input_dna):,} nt)."
                        st.warning("No prepared strands found. " + loaded_note)
                    else:
                        st.info("No DNA is available yet. Run Encoding and Strand Preparation first.")

            elif source == "Upload file without errors":
                up = st.file_uploader(
                    "Upload clean DNA strands file",
                    type=["txt", "dna", "fasta", "fa", "csv"],
                    key="decode_upload_clean_file",
                )
                if up is not None:
                    text = read_uploaded_text(up)
                    if up.name.lower().endswith(".csv"):
                        try:
                            df = pd.read_csv(io.StringIO(text))
                            st.session_state["decode_uploaded_df"] = df
                            payload_col = _find_column(df, ["Payload", "payload"])
                            full_col = _find_column(df, ["Full strand", "Full Strand", "full_strand", "strand", "sequence", "DNA strand"])
                            options = []
                            if payload_col:
                                options.append("Use Payload column")
                            if full_col:
                                options.append("Extract from Full strand and remove filler")
                            options.append("Read all DNA-like characters")
                            parser = st.selectbox("Clean file decoding source", options, key="decode_clean_parser")

                            if parser == "Use Payload column" and payload_col:
                                input_dna = _dna_from_column(df, payload_col)
                                loaded_note = f"Loaded clean Payload column `{payload_col}` ({len(input_dna):,} nt)."
                                st.success(loaded_note)
                            elif parser == "Extract from Full strand and remove filler" and full_col:
                                vals = _render_full_strand_parser_controls("decode_clean_full", current_encoded_len)
                                fbr_len, index_len, rbr_len, original_dna_len, filled_nt_to_remove, use_row_lengths = vals
                                input_dna, before_trim_len, removed_nt, rule = _extract_payload_from_full_strand_df_v2(
                                    df,
                                    full_col,
                                    fbr_len=fbr_len,
                                    index_len=index_len,
                                    rbr_len=rbr_len,
                                    original_dna_len=original_dna_len,
                                    filled_nt_to_remove=filled_nt_to_remove,
                                    use_row_payload_or_filler_lengths=use_row_lengths,
                                    substitute_full_strand=False,
                                )
                                loaded_note = f"Extracted clean payload from `{full_col}`: {before_trim_len:,} nt before trim → {len(input_dna):,} nt; removed {removed_nt:,} nt ({rule})."
                                st.success(loaded_note)
                            else:
                                input_dna = clean_dna(text)
                                loaded_note = f"Loaded all DNA-like characters ({len(input_dna):,} nt)."
                                st.warning(loaded_note)
                        except Exception as e:
                            input_dna = clean_dna(text)
                            st.warning(f"CSV parsing failed; loaded DNA-like text only. {e}")
                    else:
                        text_parser = st.selectbox(
                            "How should this clean DNA text/FASTA be read?",
                            ["Read as payload DNA", "Full strands per line/FASTA and remove filler"],
                            key="decode_clean_text_parser",
                        )
                        if text_parser == "Read as payload DNA":
                            input_dna = clean_dna(text)
                            filled_nt_to_remove = st.number_input("Filled nt to remove from raw DNA end", min_value=0, value=0, step=1, key="decode_clean_raw_trim")
                            if filled_nt_to_remove:
                                trim = min(int(filled_nt_to_remove), len(input_dna))
                                input_dna = input_dna[:-trim] if trim else input_dna
                            loaded_note = f"Loaded clean DNA text ({len(input_dna):,} nt)."
                            st.success(loaded_note)
                        else:
                            seqs = _dna_records_from_text(text)
                            df_text = pd.DataFrame({"No.": list(range(1, len(seqs) + 1)), "Full strand": seqs})
                            vals = _render_full_strand_parser_controls("decode_clean_text_full", current_encoded_len)
                            fbr_len, index_len, rbr_len, original_dna_len, filled_nt_to_remove, use_row_lengths = vals
                            input_dna, before_trim_len, removed_nt, rule = _extract_payload_from_full_strand_df_v2(
                                df_text,
                                "Full strand",
                                fbr_len=fbr_len,
                                index_len=index_len,
                                rbr_len=rbr_len,
                                original_dna_len=original_dna_len,
                                filled_nt_to_remove=filled_nt_to_remove,
                                use_row_payload_or_filler_lengths=use_row_lengths,
                                substitute_full_strand=False,
                            )
                            loaded_note = f"Read {len(seqs):,} clean full strands: {before_trim_len:,} nt before trim → {len(input_dna):,} nt; removed {removed_nt:,} nt ({rule})."
                            st.success(loaded_note)

            else:
                up = st.file_uploader(
                    "Upload substitute DNA strands file",
                    type=["txt", "dna", "fasta", "fa", "csv"],
                    key="decode_upload_errored_file",
                )
                if up is not None:
                    text = read_uploaded_text(up)
                    if up.name.lower().endswith(".csv"):
                        try:
                            df = pd.read_csv(io.StringIO(text))
                            st.session_state["decode_uploaded_df"] = df
                            _display_error_stats_if_available(df)
                            substitute_payload_col = _find_column(df, ["Substitute payload", "Substitute Payload", "Errored payload", "Errored Payload", "error_payload", "mutated_payload"])
                            substitute_full_col = _find_column(df, ["Substitute full strand", "Substitute Full Strand", "Errored full strand", "Errored Full Strand", "substitute_full_strand", "errored_full_strand", "mutated_full_strand"])
                            payload_col = _find_column(df, ["Payload", "payload"])
                            full_col = _find_column(df, ["Full strand", "Full Strand", "full_strand", "strand", "sequence", "DNA strand"])
                            options = []
                            if substitute_payload_col:
                                options.append("Use Substitute payload column")
                            if substitute_full_col:
                                options.append("Extract from Substitute full strand and remove filler")
                            if payload_col:
                                options.append("Fallback: use clean Payload column")
                            if full_col:
                                options.append("Fallback: extract from clean Full strand")
                            options.append("Read all DNA-like characters")
                            parser = st.selectbox("Substitute file source", options, key="decode_errored_parser")

                            if parser == "Use Substitute payload column" and substitute_payload_col:
                                input_dna = _dna_from_column(df, substitute_payload_col)
                                loaded_note = f"Loaded Substitute payload column `{substitute_payload_col}` ({len(input_dna):,} nt)."
                                st.success(loaded_note)
                            elif parser == "Extract from Substitute full strand and remove filler" and substitute_full_col:
                                st.warning("Use Substitute payload when available. Full-strand parsing is less reliable.")
                                vals = _render_full_strand_parser_controls("decode_errored_full", current_encoded_len)
                                fbr_len, index_len, rbr_len, original_dna_len, filled_nt_to_remove, use_row_lengths = vals
                                input_dna, before_trim_len, removed_nt, rule = _extract_payload_from_full_strand_df_v2(
                                    df,
                                    substitute_full_col,
                                    fbr_len=fbr_len,
                                    index_len=index_len,
                                    rbr_len=rbr_len,
                                    original_dna_len=original_dna_len,
                                    filled_nt_to_remove=filled_nt_to_remove,
                                    use_row_payload_or_filler_lengths=use_row_lengths,
                                    substitute_full_strand=True,
                                )
                                loaded_note = f"Extracted substitute payload from `{substitute_full_col}`: {before_trim_len:,} nt before trim → {len(input_dna):,} nt; removed {removed_nt:,} nt ({rule})."
                                st.success(loaded_note)
                            elif parser == "Fallback: use clean Payload column" and payload_col:
                                input_dna = _dna_from_column(df, payload_col)
                                loaded_note = f"No substitute payload selected. Loaded clean Payload column `{payload_col}` ({len(input_dna):,} nt)."
                                st.warning(loaded_note)
                            elif parser == "Fallback: extract from clean Full strand" and full_col:
                                vals = _render_full_strand_parser_controls("decode_errored_clean_full", current_encoded_len)
                                fbr_len, index_len, rbr_len, original_dna_len, filled_nt_to_remove, use_row_lengths = vals
                                input_dna, before_trim_len, removed_nt, rule = _extract_payload_from_full_strand_df_v2(
                                    df,
                                    full_col,
                                    fbr_len=fbr_len,
                                    index_len=index_len,
                                    rbr_len=rbr_len,
                                    original_dna_len=original_dna_len,
                                    filled_nt_to_remove=filled_nt_to_remove,
                                    use_row_payload_or_filler_lengths=use_row_lengths,
                                    substitute_full_strand=False,
                                )
                                loaded_note = f"Fallback extracted clean payload from `{full_col}` ({len(input_dna):,} nt)."
                                st.warning(loaded_note)
                            else:
                                input_dna = clean_dna(text)
                                loaded_note = f"Loaded all DNA-like characters from substitute file ({len(input_dna):,} nt)."
                                st.warning(loaded_note)
                        except Exception as e:
                            input_dna = clean_dna(text)
                            st.warning(f"CSV parsing failed; loaded DNA-like text only. {e}")
                    else:
                        text_parser = st.selectbox(
                            "How should this substitute DNA text/FASTA be read?",
                            ["Read as substitute payload DNA", "Substitute full strands per line/FASTA and remove filler"],
                            key="decode_errored_text_parser",
                        )
                        if text_parser == "Read as substitute payload DNA":
                            input_dna = clean_dna(text)
                            loaded_note = f"Loaded substitute DNA payload text ({len(input_dna):,} nt)."
                            st.success(loaded_note)
                        else:
                            st.warning("Full-strand text needs fixed boundaries; use Substitute payload CSV when possible.")
                            seqs = _dna_records_from_text(text)
                            df_text = pd.DataFrame({"No.": list(range(1, len(seqs) + 1)), "Substitute full strand": seqs})
                            vals = _render_full_strand_parser_controls("decode_errored_text_full", current_encoded_len)
                            fbr_len, index_len, rbr_len, original_dna_len, filled_nt_to_remove, use_row_lengths = vals
                            input_dna, before_trim_len, removed_nt, rule = _extract_payload_from_full_strand_df_v2(
                                df_text,
                                "Substitute full strand",
                                fbr_len=fbr_len,
                                index_len=index_len,
                                rbr_len=rbr_len,
                                original_dna_len=original_dna_len,
                                filled_nt_to_remove=filled_nt_to_remove,
                                use_row_payload_or_filler_lengths=use_row_lengths,
                                substitute_full_strand=True,
                            )
                            loaded_note = f"Read {len(seqs):,} substitute full strands: {before_trim_len:,} nt before trim → {len(input_dna):,} nt; removed {removed_nt:,} nt ({rule})."
                            st.success(loaded_note)

            st.session_state["decode_input_dna"] = input_dna
            if input_dna:
                st.caption(f"Current decoding DNA length: {len(input_dna):,} nt")

            st.markdown("### Decoding method")
            decode_method = st.radio(
                "Mapping selection",
                ["Auto-detect mapping", "Manual mapping"],
                horizontal=True,
                key="decode_mapping_mode",
            )
            manual_mapping = None
            if decode_method == "Manual mapping":
                default_mapping = st.session_state.get("encoding_mapping", MAPPING_OPTIONS[0])
                manual_mapping = st.selectbox(
                    "Rule base",
                    MAPPING_OPTIONS,
                    index=MAPPING_OPTIONS.index(default_mapping) if default_mapping in MAPPING_OPTIONS else 0,
                    key="decode_manual_mapping",
                )

            st.markdown("### Settings")
            with st.expander("Output extension", expanded=False):
                st.caption("Choose how decoded bytes should be saved when the file cannot be restored automatically.")
                default_force_mapping = _default_decode_mapping(manual_mapping)
                force_mapping = st.selectbox(
                    "Rule base",
                    MAPPING_OPTIONS,
                    index=MAPPING_OPTIONS.index(default_force_mapping) if default_force_mapping in MAPPING_OPTIONS else 0,
                    key="decode_output_mapping",
                )
                ext_options = _extension_options()
                default_ext = _candidate_extension_default()
                force_extension = st.selectbox(
                    "File extension",
                    ext_options,
                    index=ext_options.index(default_ext) if default_ext in ext_options else 0,
                    key="decode_output_extension",
                )
                custom_ext = st.text_input(
                    "Custom extension",
                    value="",
                    placeholder="Optional, e.g. .gz or .webp",
                    key="decode_output_custom_extension",
                )
                effective_force_ext = _clean_extension(custom_ext or force_extension)
                force_now = st.button("Create output file", use_container_width=True, key="btn_decode_output_now")
                if force_now:
                    if not input_dna:
                        st.error("No DNA input is available.")
                    else:
                        try:
                            info = _write_forced_decoded_file(
                                input_dna,
                                force_mapping,
                                effective_force_ext,
                                reason="User saved decoded bytes with selected extension.",
                            )
                            st.session_state["forced_decode_info"] = info
                            st.session_state["decode_failure_info"] = {
                                "status": "Output file created",
                                "reason": "Selected extension was applied to decoded bytes; restoration is not confirmed.",
                            }
                            st.success(f"Output file created as {effective_force_ext}.")
                        except Exception as e:
                            st.error(f"Output file creation failed: {e}")

            run = st.button("Decoding", type="primary", use_container_width=True, key="btn_run_decoding")
            if run:
                if not input_dna:
                    st.error("No DNA input is available for decoding.")
                else:
                    try:
                        with st.spinner("Decoding DNA and detecting output file..."):
                            if decode_method == "Manual mapping" and manual_mapping:
                                best, table = _decode_with_manual_mapping(input_dna, manual_mapping)
                            else:
                                best, table = blind_decode_dna(input_dna)
                            out_dir = WORK_ROOT / "decoded" / uuid.uuid4().hex
                            restore = write_restored_file(best["data"], str(out_dir), preferred_name="restored")
                            st.session_state["decode_table"] = table
                            st.session_state["decoded_best"] = best
                            st.session_state["restored_info"] = restore
                            st.session_state["decode_loaded_note"] = loaded_note
                            st.session_state["decode_input_label"] = decode_input_label
                            st.session_state["decode_failure_info"] = None
                            st.session_state["forced_decode_info"] = None
                        st.success("Decoded.")
                    except Exception as e:
                        # Auto-detection can fail for substituted/corrupted payloads.
                        # In that case, still try to decode bytes with the selected rule base
                        # and force them to the selected extension so the user can download them.
                        reason = str(e)
                        fallback_mapping = force_mapping if 'force_mapping' in locals() else _default_decode_mapping(manual_mapping)
                        fallback_ext = effective_force_ext if 'effective_force_ext' in locals() else _candidate_extension_default()
                        try:
                            forced_info = _write_forced_decoded_file(
                                input_dna,
                                fallback_mapping,
                                fallback_ext,
                                reason=reason,
                            )
                            st.session_state["forced_decode_info"] = forced_info
                            st.session_state["decode_failure_info"] = {
                                "status": "Cannot restore correctly",
                                "reason": reason,
                            }
                            st.session_state["decode_table"] = _force_output_table(forced_info)
                            st.session_state["decoded_best"] = None
                            st.session_state["restored_info"] = None
                            st.session_state["decode_loaded_note"] = loaded_note
                            st.session_state["decode_input_label"] = decode_input_label
                            st.warning("Cannot restore correctly. A decoded output file was created for download.")
                        except Exception as force_error:
                            st.session_state["decode_failure_info"] = {
                                "status": "Cannot restore correctly",
                                "reason": reason,
                                "force_error": str(force_error),
                            }
                            st.session_state["forced_decode_info"] = None
                            st.session_state["decoded_best"] = None
                            st.session_state["restored_info"] = None
                            st.error(f"{reason} Output file creation also failed: {force_error}")

        with right:
            st.markdown("### Result")
            # Mapping table is kept in session for debugging/export, but hidden from the main UI.
            restore = st.session_state.get("restored_info")
            best = st.session_state.get("decoded_best")
            failure = st.session_state.get("decode_failure_info")
            forced = st.session_state.get("forced_decode_info")
            if restore and best:
                magic = restore.get("magic", {})
                c1, c2 = st.columns(2)
                c1.metric("File extension", magic.get("kind", "unknown"))
                c2.metric("Size", fmt_bytes(restore.get("size_bytes")))
                note = st.session_state.get("decode_loaded_note")
                if note:
                    st.caption(note)

                _preview_file_with_unique_text_key(restore.get("preview_path"), "Output preview", "decode_restored")
                file_path = restore.get("file_path")
                if file_path and os.path.exists(file_path):
                    download_bytes_button(
                        "Download file",
                        Path(file_path).read_bytes(),
                        os.path.basename(file_path),
                        magic.get("mime", "application/octet-stream"),
                    )

                extracted_path = restore.get("extracted_path")
                if extracted_path and os.path.exists(extracted_path):
                    download_bytes_button(
                        "Download extracted file",
                        Path(extracted_path).read_bytes(),
                        os.path.basename(extracted_path),
                        "application/octet-stream",
                    )
            elif forced:
                st.markdown("#### Decode result")
                c1, c2, c3 = st.columns(3)
                c1.metric("Output extension", forced.get("extension", ".bin"))
                c2.metric("Detected content", forced.get("magic_kind", "unknown"))
                c3.metric("Size", fmt_bytes(forced.get("size_bytes")))

                ext_message = forced.get("extension_message")
                if ext_message:
                    if forced.get("extension_match"):
                        st.success(ext_message)
                    else:
                        st.warning(ext_message)

                reason = (failure or {}).get("reason") or forced.get("reason")
                if reason:
                    st.caption(f"Reason: {reason}")
                st.caption("The selected extension changes how the file is saved; it does not convert the decoded bytes.")

                forced_path = forced.get("forced_path")
                raw_path = forced.get("raw_path")
                if forced_path and os.path.exists(forced_path):
                    _preview_file_with_unique_text_key(forced_path, "Decoded output preview", "decode_output_preview")
                    download_bytes_button(
                        f"Download {forced.get('extension', '.bin')} file",
                        Path(forced_path).read_bytes(),
                        os.path.basename(forced_path),
                        "application/octet-stream",
                    )
                if raw_path and os.path.exists(raw_path):
                    download_bytes_button(
                        "Download raw .bin file",
                        Path(raw_path).read_bytes(),
                        os.path.basename(raw_path),
                        "application/octet-stream",
                    )
            else:
                st.info("Run decoding to restore the file.")


def _domain_label_from_magic(m) -> str:
    if not m:
        return "file"
    if m.kind in IMAGE_KINDS:
        return "image"
    if m.kind in AUDIO_KINDS:
        return "audio"
    if m.kind in VIDEO_KINDS:
        return "video"
    if m.kind == "text":
        return "text"
    return "file"


def _preview_titles(domain: str) -> tuple[str, str, str]:
    if domain == "image":
        return "Input image", "Restored image", "Image validation"
    if domain == "audio":
        return "Input audio", "Restored audio", "Audio validation"
    if domain == "video":
        return "Input video", "Restored video", "Video validation"
    if domain == "text":
        return "Input text", "Restored text", "Text validation"
    return "Input file", "Restored file", "File validation"


def _ffprobe_metadata(path: str) -> dict:
    """Return simple audio/video metadata using ffprobe when available."""
    if not path or not os.path.exists(path):
        return {"ok": False, "reason": "file missing"}
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"ok": False, "reason": "ffprobe not available"}
    try:
        cmd = [
            ffprobe,
            "-v", "error",
            "-show_entries",
            "format=duration,size,format_name:stream=codec_type,codec_name,width,height,avg_frame_rate,sample_rate,channels,duration",
            "-of", "json",
            path,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
        if proc.returncode != 0:
            return {"ok": False, "reason": proc.stderr.strip()[:200] or "ffprobe failed"}
        data = json.loads(proc.stdout or "{}")
        streams = data.get("streams", []) or []
        fmt = data.get("format", {}) or {}
        out = {
            "ok": True,
            "format": fmt.get("format_name", "—"),
            "duration": _safe_float(fmt.get("duration"), None),
            "size": _safe_int(fmt.get("size"), 0),
            "audio": None,
            "video": None,
        }
        for st_item in streams:
            if st_item.get("codec_type") == "audio" and out["audio"] is None:
                out["audio"] = {
                    "codec": st_item.get("codec_name", "—"),
                    "sample_rate": _safe_int(st_item.get("sample_rate"), 0),
                    "channels": _safe_int(st_item.get("channels"), 0),
                    "duration": _safe_float(st_item.get("duration"), out["duration"]),
                }
            if st_item.get("codec_type") == "video" and out["video"] is None:
                out["video"] = {
                    "codec": st_item.get("codec_name", "—"),
                    "width": _safe_int(st_item.get("width"), 0),
                    "height": _safe_int(st_item.get("height"), 0),
                    "fps": _parse_fps(st_item.get("avg_frame_rate")),
                    "duration": _safe_float(st_item.get("duration"), out["duration"]),
                }
        return out
    except Exception as e:
        return {"ok": False, "reason": str(e)}


def _safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _parse_fps(value) -> float:
    try:
        s = str(value or "")
        if "/" in s:
            a, b = s.split("/", 1)
            b_val = float(b)
            return float(a) / b_val if b_val else 0.0
        return float(s)
    except Exception:
        return 0.0


def _duration_match(a, b) -> bool:
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= max(0.10, 0.01 * max(float(a), float(b), 1.0))


def _render_audio_validation(input_path: str, restored_path: str) -> None:
    a = _ffprobe_metadata(input_path)
    b = _ffprobe_metadata(restored_path)
    if not a.get("ok") or not b.get("ok"):
        st.info("Audio metadata check needs ffprobe. Showing file size and hash only.")
        return
    aa = a.get("audio") or {}
    bb = b.get("audio") or {}
    dur_a = aa.get("duration") or a.get("duration")
    dur_b = bb.get("duration") or b.get("duration")
    c1, c2, c3 = st.columns(3)
    c1.metric("Duration", "Match" if _duration_match(dur_a, dur_b) else "Different")
    c2.metric("Sample rate", "Match" if aa.get("sample_rate") and aa.get("sample_rate") == bb.get("sample_rate") else "Different")
    c3.metric("Channels", "Match" if aa.get("channels") and aa.get("channels") == bb.get("channels") else "Different")
    st.caption(
        f"Input: {dur_a or 0:.3f}s, {aa.get('sample_rate', '—')} Hz, {aa.get('channels', '—')} ch | "
        f"Restored: {dur_b or 0:.3f}s, {bb.get('sample_rate', '—')} Hz, {bb.get('channels', '—')} ch"
    )


def _render_video_validation(input_path: str, restored_path: str) -> None:
    a = _ffprobe_metadata(input_path)
    b = _ffprobe_metadata(restored_path)
    if not a.get("ok") or not b.get("ok"):
        st.info("Video metadata check needs ffprobe. Showing file size and hash only.")
        return
    va = a.get("video") or {}
    vb = b.get("video") or {}
    dur_a = va.get("duration") or a.get("duration")
    dur_b = vb.get("duration") or b.get("duration")
    res_a = (va.get("width"), va.get("height"))
    res_b = (vb.get("width"), vb.get("height"))
    fps_match = abs(float(va.get("fps") or 0) - float(vb.get("fps") or 0)) <= 0.5
    c1, c2, c3 = st.columns(3)
    c1.metric("Duration", "Match" if _duration_match(dur_a, dur_b) else "Different")
    c2.metric("Resolution", "Match" if res_a == res_b and res_a != (0, 0) else "Different")
    c3.metric("Frame rate", "Match" if fps_match else "Different")
    st.caption(
        f"Input: {dur_a or 0:.3f}s, {res_a[0] or '—'}×{res_a[1] or '—'}, {va.get('fps', 0):.2f} fps | "
        f"Restored: {dur_b or 0:.3f}s, {res_b[0] or '—'}×{res_b[1] or '—'}, {vb.get('fps', 0):.2f} fps"
    )


def _preview_file_with_unique_text_key(path: Optional[str], title: str, key_prefix: str) -> None:
    """Preview files in Analysis with unique text_area keys to avoid Streamlit duplicate IDs."""
    st.markdown(f"#### {title}")
    if not path or not os.path.exists(path):
        st.info("No file available.")
        return
    size = os.path.getsize(path)
    data_head = Path(path).read_bytes()[:4096]
    m = detect_magic(Path(path).read_bytes()[: min(size, 1024 * 1024)]) if size <= 512 * 512 else detect_magic(data_head)
    ext = (m.ext if m else Path(path).suffix).lower()
    kind = m.kind if m else "unknown"

    try:
        if kind in IMAGE_KINDS or ext in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}:
            st.image(
                path,
                use_container_width=False,
                width=260,
            )
        elif kind in AUDIO_KINDS or ext in {".wav", ".mp3", ".ogg", ".opus", ".flac", ".m4a", ".aac"}:
            st.audio(path)
        elif kind in VIDEO_KINDS or ext in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}:
            st.video(path)
        elif kind == "text" or ext in {".txt", ".md", ".json", ".csv", ".tsv", ".log", ".xml", ".yaml", ".yml", ".html", ".py", ".js"}:
            text = Path(path).read_text(encoding="utf-8", errors="ignore")
            safe_key = f"analysis_text_preview_{key_prefix}_{abs(hash(str(path))) % 10_000_000}"
            st.text_area("Text preview", value=text[:15000], height=TEXT_PREVIEW_HEIGHT, label_visibility="collapsed", key=safe_key)
        elif kind == "pdf" or ext == ".pdf":
            st.info("PDF inline preview is not shown. Use download to inspect.")
        else:
            st.info("Preview is not available for this file type.")
    except Exception as e:
        st.warning(f"Preview failed: {e}")



def render_panel_6_analysis() -> None:
    with st.container(border=True):
        step_header(6, "Analysis")

        input_path = st.session_state.get("input_path")
        stored_path = st.session_state.get("stored_file_path")
        restore = st.session_state.get("restored_info") or {}
        restored_path = restore.get("file_path")
        preview_path = restore.get("preview_path")
        mode = st.session_state.get("stored_mode", st.session_state.get("storage_mode", "—"))

        if not input_path:
            st.info("Upload a file first.")
            return

        if not restored_path or not os.path.exists(restored_path):
            st.info("Run decoding to check DNA recovery.")
            return

        input_bytes = Path(input_path).read_bytes() if os.path.exists(input_path) else b""
        restored_bytes = Path(restored_path).read_bytes()
        stored_bytes = st.session_state.get("stored_bytes", b"") or b""

        # Analysis is for DNA decoding only. Quality metrics are shown in Compression.
        if mode == "Non-compression":
            before_path = input_path
            expected_bytes = input_bytes
            before_label = "Before DNA encoding"
        else:
            before_path = stored_path or input_path
            expected_bytes = stored_bytes
            before_label = "Before DNA encoding"

        bit_match = bool(expected_bytes) and sha256_bytes(expected_bytes) == sha256_bytes(restored_bytes)

        top_left, top_right = st.columns([1.2, 1], gap="large")
        with top_left:
            st.markdown("### DNA recovery")
            p1, p2 = st.columns(2)
            with p1:
                _preview_file_with_unique_text_key(before_path, before_label, "analysis_before_dna")
            with p2:
                _preview_file_with_unique_text_key(preview_path or restored_path, "After DNA decoding", "analysis_after_dna")

        with top_right:
            st.markdown("### Result")
            st.metric("Recovery", "Passed" if bit_match else "Failed")
            st.metric("Bit-to-bit", "Same" if bit_match else "Different")
            c1, c2 = st.columns(2)
            c1.metric("Before size", fmt_bytes(len(expected_bytes)))
            c2.metric("After size", fmt_bytes(len(restored_bytes)))

            if bit_match:
                st.success("DNA decoding reproduced the stored bytes exactly.")
            else:
                st.warning("Decoded bytes differ from the stored bytes.")

            st.caption("Compression quality is checked in Step 2. This step only checks recovery after DNA decoding.")

            file_path = restore.get("file_path")
            if file_path and os.path.exists(file_path):
                magic = restore.get("magic", {}) or {}
                download_bytes_button(
                    "Download decoded file",
                    Path(file_path).read_bytes(),
                    os.path.basename(file_path),
                    magic.get("mime", "application/octet-stream"),
                )

            extracted_path = restore.get("extracted_path")
            if extracted_path and os.path.exists(extracted_path):
                download_bytes_button(
                    "Download extracted file",
                    Path(extracted_path).read_bytes(),
                    os.path.basename(extracted_path),
                    "application/octet-stream",
                )
