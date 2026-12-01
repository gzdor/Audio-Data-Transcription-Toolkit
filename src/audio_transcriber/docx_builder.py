#!/usr/bin/env python3
"""
Stage 3: Executive Summary Word Document (.docx) Builder.
Provides reusable OpenXML styling (Deep Navy / Slate Blue headers, alternating
table row shading, callout boxes, contact directories, time-indexed sections,
and automated report generation with hardware/timing telemetry).
"""

import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from .postprocess import sec_to_hms

COLOR_PRIMARY = RGBColor(0x1B, 0x36, 0x5D)    # Deep Navy
COLOR_SECONDARY = RGBColor(0x00, 0x66, 0x99)  # Slate Blue
COLOR_DARK = RGBColor(0x22, 0x22, 0x22)       # Charcoal Body


class MeetingReportBuilder:
    """Helper class for programmatically constructing executive summary .docx deliverables."""

    def __init__(self, margin_inches: float = 0.85):
        self.doc = docx.Document()
        for section in self.doc.sections:
            section.top_margin = Inches(margin_inches)
            section.bottom_margin = Inches(margin_inches)
            section.left_margin = Inches(margin_inches)
            section.right_margin = Inches(margin_inches)

    def add_title(self, text: str):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(text)
        run.font.name = "Calibri"
        run.font.size = Pt(21)
        run.font.bold = True
        run.font.color.rgb = COLOR_PRIMARY
        return p

    def add_subtitle(self, text: str):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(12)
        run = p.add_run(text)
        run.font.name = "Calibri"
        run.font.size = Pt(11.5)
        run.font.italic = True
        run.font.color.rgb = COLOR_SECONDARY
        return p

    def add_h1(self, text: str):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = "Calibri"
        run.font.size = Pt(14.5)
        run.font.bold = True
        run.font.color.rgb = COLOR_PRIMARY
        return p

    def add_h2(self, text: str):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = "Calibri"
        run.font.size = Pt(11.5)
        run.font.bold = True
        run.font.color.rgb = COLOR_SECONDARY
        return p

    def add_body(self, text: str, bold_prefix: Optional[str] = None):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.12
        if bold_prefix:
            r_pre = p.add_run(bold_prefix)
            r_pre.font.name = "Calibri"
            r_pre.font.size = Pt(10.5)
            r_pre.font.bold = True
            r_pre.font.color.rgb = COLOR_DARK
        r_body = p.add_run(text)
        r_body.font.name = "Calibri"
        r_body.font.size = Pt(10.5)
        r_body.font.color.rgb = COLOR_DARK
        return p

    def add_bullet(self, text: str, bold_prefix: Optional[str] = None, level: int = 0):
        p = self.doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.12
        p.paragraph_format.left_indent = Inches(0.25 * (level + 1))
        if bold_prefix:
            r_pre = p.add_run(bold_prefix)
            r_pre.font.name = "Calibri"
            r_pre.font.size = Pt(10.5)
            r_pre.font.bold = True
            r_pre.font.color.rgb = COLOR_DARK
        r_body = p.add_run(text)
        r_body.font.name = "Calibri"
        r_body.font.size = Pt(10.5)
        r_body.font.color.rgb = COLOR_DARK
        return p

    def add_callout(self, text: str, title: str = "KEY TAKEAWAY"):
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = tbl.cell(0, 0)
        cell.width = Inches(6.8)
        tcPr = cell._tc.get_or_add_tcPr()
        shd = parse_xml(r'<w:shd {} w:fill="F0F4F8"/>'.format(nsdecls("w")))
        tcPr.append(shd)
        borders = parse_xml(
            r'<w:tcBorders {}><w:top w:val="none"/><w:left w:val="single" w:sz="24" w:space="0" w:color="1B365D"/><w:bottom w:val="none"/><w:right w:val="none"/></w:tcBorders>'.format(
                nsdecls("w")
            )
        )
        tcPr.append(borders)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r_title = p.add_run(f"[{title}] ")
        r_title.font.name = "Calibri"
        r_title.font.size = Pt(10)
        r_title.font.bold = True
        r_title.font.color.rgb = COLOR_PRIMARY
        r_txt = p.add_run(text)
        r_txt.font.name = "Calibri"
        r_txt.font.size = Pt(10)
        r_txt.font.color.rgb = COLOR_DARK
        p_after = self.doc.add_paragraph()
        p_after.paragraph_format.space_before = Pt(0)
        p_after.paragraph_format.space_after = Pt(4)

    def add_metadata_table(self, rows_data: Sequence[Tuple[str, str]]):
        tbl = self.doc.add_table(rows=len(rows_data), cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for idx, (label, val) in enumerate(rows_data):
            row = tbl.rows[idx]
            c0, c1 = row.cells[0], row.cells[1]
            c0.width = Inches(1.8)
            c1.width = Inches(5.0)
            p0 = c0.paragraphs[0]
            p0.paragraph_format.space_after = Pt(2)
            r0 = p0.add_run(label)
            r0.font.name = "Calibri"
            r0.font.bold = True
            r0.font.size = Pt(9.5)
            r0.font.color.rgb = COLOR_PRIMARY
            p1 = c1.paragraphs[0]
            p1.paragraph_format.space_after = Pt(2)
            r1 = p1.add_run(val)
            r1.font.name = "Calibri"
            r1.font.size = Pt(9.5)
            r1.font.color.rgb = COLOR_DARK
            for c in (c0, c1):
                tcPr = c._tc.get_or_add_tcPr()
                shd = parse_xml(
                    r'<w:shd {} w:fill="{}"/>'.format(
                        nsdecls("w"), "F4F6F9" if idx % 2 == 0 else "FFFFFF"
                    )
                )
                tcPr.append(shd)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(6)

    def add_styled_table(
        self,
        headers: Sequence[str],
        rows_data: Sequence[Sequence[str]],
        col_widths_inches: Optional[Sequence[float]] = None,
        font_size_pt: float = 9.0,
    ):
        tbl = self.doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for idx, h in enumerate(headers):
            cell = tbl.rows[0].cells[idx]
            p = cell.paragraphs[0]
            r = p.add_run(h)
            r.font.name = "Calibri"
            r.font.bold = True
            r.font.size = Pt(font_size_pt)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            tcPr = cell._tc.get_or_add_tcPr()
            shd = parse_xml(r'<w:shd {} w:fill="1B365D"/>'.format(nsdecls("w")))
            tcPr.append(shd)

        for row_idx, data in enumerate(rows_data, start=1):
            row = tbl.rows[row_idx]
            for col_idx, text in enumerate(data):
                cell = row.cells[col_idx]
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(2)
                r = p.add_run(str(text))
                r.font.name = "Calibri"
                r.font.size = Pt(font_size_pt)
                if col_idx == 0:
                    r.font.bold = True
                r.font.color.rgb = COLOR_DARK
                tcPr = cell._tc.get_or_add_tcPr()
                shd = parse_xml(
                    r'<w:shd {} w:fill="{}"/>'.format(
                        nsdecls("w"), "F4F6F9" if row_idx % 2 == 1 else "FFFFFF"
                    )
                )
                tcPr.append(shd)

        if col_widths_inches:
            for row in tbl.rows:
                for i, w in enumerate(col_widths_inches):
                    row.cells[i].width = Inches(w)

        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)
        return tbl

    def save(self, output_path: str) -> str:
        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        try:
            self.doc.save(output_path)
            return output_path
        except PermissionError:
            # Target .docx is locked (e.g., currently open in Microsoft Word) -> save timestamped copy
            stem, ext = os.path.splitext(output_path)
            fallback = f"{stem}-{datetime.now().strftime('%Y%m%d-%H%M%S')}{ext}"
            self.doc.save(fallback)
            return fallback


def build_auto_docx_report(
    output_docx_path: str,
    audio_path: str,
    segments: List[Dict],
    grouped_blocks: List[Dict],
    timings: Dict[str, Any],
    hardware_summary: str,
    executive_summary: Optional[Any] = None,
    transcript_txt_path: Optional[str] = None,
    prompt_md_path: Optional[str] = None,
    include_raw_transcript: bool = False,
) -> str:
    """
    Generate a publication-grade Microsoft Word (.docx) Executive Summary Report.

    - When `executive_summary` (ExecutiveReportData from an offline local LLM such as
      Ollama qwen2.5:7b, qwen2.5:3b, or llama3.2:3b) is provided, renders a true
      synthesized Executive Summary modeled after formal executive briefings:
        1. Executive Summary (2–3 narrative prose paragraphs + Core Takeaway callout)
        2. Thematic & Chronological Discussion Breakdown (synthesized headings & bullets)
        3. Key Entities, Technical Figures, Costs & References Table
        4. Action Items, Decisions & Next Steps Table
        Appendix A: Processing Telemetry & Companion Transcript Reference
        Appendix B (optional): Full Time-Indexed Transcript (if `include_raw_transcript=True`)

    - When `executive_summary` is None (no local offline LLM configured/running), renders
      an honest Time-Indexed Audio Transcript Report without faking an Executive Summary
      from raw transcript fragments, and directs the user to enable Ollama or use the
      companion prompt markdown bundle.
    """
    builder = MeetingReportBuilder()
    base_name = os.path.basename(audio_path)
    dur_sec = float(timings.get("audio_duration_sec", 0.0))
    speech_sec = float(timings.get("speech_duration_sec", 0.0)) or dur_sec
    wall_sec = float(timings.get("total_wall_sec", 0.01))
    speedup = float(timings.get("speedup_x_rt", 0.0))
    rtf = float(timings.get("rtf", 0.0))
    total_words = sum(len(s.get("text", "").split()) for s in segments)
    wpm = (total_words / (speech_sec / 60.0)) if speech_sec > 0 else 0.0
    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    timing_rows = [
        ("1. Media Decode & 16 kHz Resampling", f"{timings.get('decode_sec', 0.0):.2f}s", f"{timings.get('decode_pct', 0.0):.1f}%"),
        ("2. High-Pass + RMS AGC Speech Enhancement", f"{timings.get('enhance_sec', 0.0):.2f}s", f"{timings.get('enhance_pct', 0.0):.1f}%"),
        ("3. Model Initialization (Amortized)", f"{timings.get('model_load_sec', 0.0):.2f}s", f"{timings.get('model_load_pct', 0.0):.1f}%"),
        ("4. VAD + ASR Inference", f"{timings.get('inference_sec', 0.0):.2f}s", f"{timings.get('inference_pct', 0.0):.1f}%"),
        ("5. Regex Post-Processing & Grouping", f"{timings.get('postprocess_sec', 0.0):.2f}s", f"{timings.get('postprocess_pct', 0.0):.1f}%"),
    ]
    if float(timings.get("summarize_sec", 0.0)) > 0.0:
        timing_rows.append(
            ("6. Offline LLM Executive Synthesis", f"{timings.get('summarize_sec', 0.0):.2f}s", f"{timings.get('summarize_pct', 0.0):.1f}%")
        )
    timing_rows.append(("Total End-to-End Pipeline Wall Time", f"{wall_sec:.2f}s ({speedup:.1f}x RT)", "100.0%"))

    # ==========================================================================
    # MODE A: True LLM-Synthesized Executive Summary Report
    # ==========================================================================
    if executive_summary is not None:
        builder.add_title(executive_summary.report_title)
        builder.add_subtitle(f"{executive_summary.subtitle} | Generated {gen_ts}")

        meta_rows = [
            ("Source Recording", f"{base_name} ({timings.get('file_size_mb', 0.0):.2f} MB | {timings.get('container_info', 'Audio/Video')})"),
            ("Duration & Volume", f"{sec_to_hms(dur_sec)} ({dur_sec/60.0:.1f} min) | {total_words:,} words ({wpm:.0f} WPM)"),
            ("Conversation Type", executive_summary.conversation_type),
        ]
        if executive_summary.participants:
            meta_rows.append(("Participants", " | ".join(executive_summary.participants)))
        if executive_summary.primary_topics:
            meta_rows.append(("Primary Topics", ", ".join(executive_summary.primary_topics)))
        meta_rows.append(("Offline Synthesis Engine", f"100% Local ({executive_summary.llm_backend_used}) | Synthesis: {executive_summary.synthesis_sec:.1f}s"))
        builder.add_metadata_table(meta_rows)

        # Section 1: Executive Summary
        builder.add_h1("1. Executive Summary")
        for para in executive_summary.executive_summary_paragraphs:
            builder.add_body(para)

        if executive_summary.core_takeaway_body:
            builder.add_callout(
                executive_summary.core_takeaway_body,
                executive_summary.core_takeaway_title or "BOTTOM-LINE EXECUTIVE TAKEAWAY",
            )

        # Section 2: Thematic & Chronological Discussion Breakdown
        next_sec_num = 2
        if executive_summary.thematic_sections:
            builder.add_h1(f"{next_sec_num}. Thematic & Chronological Discussion Breakdown")
            for idx, sec in enumerate(executive_summary.thematic_sections, 1):
                tw = f" [{sec['time_window']}]" if sec.get("time_window") else ""
                builder.add_h2(f"{next_sec_num}.{idx}{tw} — {sec.get('heading', 'Topic')}")
                if sec.get("summary"):
                    builder.add_body(sec["summary"])
                for b in sec.get("bullets") or []:
                    builder.add_bullet(b.get("detail", ""), bold_prefix=b.get("prefix", ""))
            next_sec_num += 1

        # Section 3: Key Entities, Technical Figures, Costs & References
        if executive_summary.key_facts_and_entities:
            builder.add_h1(f"{next_sec_num}. Key Entities, Technical Figures, Costs & References")
            fact_rows = [
                (f.get("category", "Detail"), f.get("item", ""), f.get("details", ""))
                for f in executive_summary.key_facts_and_entities
            ]
            builder.add_styled_table(
                ["Category", "Entity / Metric / Topic", "Key Details & Context"],
                fact_rows,
                [1.4, 1.9, 3.5],
                font_size_pt=9.0,
            )
            next_sec_num += 1

        # Section 4: Action Items, Decisions & Next Steps
        if executive_summary.action_items:
            builder.add_h1(f"{next_sec_num}. Action Items, Decisions & Next Steps")
            act_rows = [
                (a.get("action", ""), a.get("owner", "Unassigned"), a.get("next_step", ""))
                for a in executive_summary.action_items
            ]
            builder.add_styled_table(
                ["Action Item / Decision", "Owner / Point of Contact", "Next Step & Context"],
                act_rows,
                [2.3, 1.6, 2.9],
                font_size_pt=9.0,
            )
            next_sec_num += 1

        # Appendix A: Processing Telemetry & Companion Files
        builder.add_h1("Appendix A. Processing Telemetry & Companion Files")
        comp_note = f"Full verbatim time-indexed transcript: {os.path.basename(transcript_txt_path)}" if transcript_txt_path else f"Source path: {audio_path}"
        builder.add_body(f"{comp_note} | Hardware: {hardware_summary} | Speedup: {speedup:.1f}x RT (RTF: {rtf:.4f}).")
        builder.add_styled_table(
            ["Pipeline Stage", "Elapsed Time", "% of Total Wall Time"],
            timing_rows,
            [3.4, 1.8, 1.6],
            font_size_pt=8.5,
        )

        # Appendix B (Optional): Full Time-Indexed Transcript
        if include_raw_transcript and grouped_blocks:
            builder.add_h1("Appendix B. Full Time-Indexed Transcript")
            current_sec = None
            for block in grouped_blocks:
                if block["section"] != current_sec:
                    current_sec = block["section"]
                    builder.add_h2(current_sec)
                t_str = f"[{sec_to_hms(block['start'])} – {sec_to_hms(block['end'])}] {block['speaker']}: "
                builder.add_bullet(" ".join(block["texts"]), bold_prefix=t_str)

        return builder.save(output_docx_path)

    # ==========================================================================
    # MODE B: Honest No-LLM Fallback (Time-Indexed Transcript Report)
    # ==========================================================================
    builder.add_title(f"Time-Indexed Audio Transcript Report: {base_name}")
    builder.add_subtitle(
        f"Verbatim ASR Transcript & Execution Telemetry (No Local LLM Synthesis Configured) | Generated {gen_ts}"
    )

    builder.add_metadata_table([
        ("Source Media File", f"{base_name} ({timings.get('file_size_mb', 0.0):.2f} MB | {timings.get('container_info', 'Audio/Video')})"),
        ("Recording Duration", f"{sec_to_hms(dur_sec)} ({dur_sec/60.0:.1f} min) | Active Speech: {sec_to_hms(speech_sec)}"),
        ("Speech & Pace", f"{len(segments)} segments | {len(grouped_blocks)} dialogue blocks | {total_words:,} words ({wpm:.0f} WPM)"),
        ("Hardware & Speed", f"{hardware_summary} | Wall Time: {wall_sec:.2f}s ({speedup:.1f}x Real-Time, RTF: {rtf:.4f})"),
    ])

    prompt_note = (
        f" A ready-to-use prompt bundle was also saved to '{os.path.basename(prompt_md_path)}'."
        if prompt_md_path
        else ""
    )
    builder.add_callout(
        "No local offline LLM server (Ollama or LM Studio) was detected during this run, so this document contains "
        "the clean time-indexed verbatim transcript rather than an abstractive Executive Summary. To enable 100% "
        "offline Executive Summary synthesis automatically, install Ollama and run one of: "
        "`ollama pull qwen2.5:7b` (best quality), `ollama pull qwen2.5:3b` (fast CPU laptop default), or "
        "`ollama pull llama3.2:3b` (lightweight Meta alternative)." + prompt_note,
        "OFFLINE EXECUTIVE SUMMARY SYNTHESIS NOT ACTIVE",
    )

    builder.add_h1("1. Time-Indexed Verbatim Transcript")
    current_sec = None
    for block in grouped_blocks:
        if block["section"] != current_sec:
            current_sec = block["section"]
            builder.add_h2(current_sec)
        t_str = f"[{sec_to_hms(block['start'])} – {sec_to_hms(block['end'])}] {block['speaker']}: "
        builder.add_bullet(" ".join(block["texts"]), bold_prefix=t_str)

    builder.add_h1("2. Pipeline Execution Timing & Telemetry")
    builder.add_styled_table(
        ["Pipeline Stage", "Elapsed Time", "% of Total Wall Time"],
        timing_rows,
        [3.4, 1.8, 1.6],
        font_size_pt=8.5,
    )

    return builder.save(output_docx_path)
