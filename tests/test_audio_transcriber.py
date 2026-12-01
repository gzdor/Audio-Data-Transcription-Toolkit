#!/usr/bin/env python3
"""
Unit test suite for audio_transcriber:
  - Multi-format audio/video probing and 16 kHz mono float32 resampling (.wav, .mp3, .m4a, .flac, .ogg, .mp4)
  - O(1)-memory High-Pass + 50 ms Block-RMS AGC speech enhancement
  - Pre-compiled regex post-processing & dialogue grouping
  - Automated Word (.docx) Executive Summary & Conversation Report generation
"""

import os
import sys
import tempfile
import unittest
import av
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from audio_transcriber import (
    SUPPORTED_MEDIA_EXTENSIONS,
    TranscriberEngine,
    build_auto_docx_report,
    clean_text,
    detect_hardware_profile,
    enhance_audio_fast,
    group_transcript_segments,
    load_and_resample_audio,
    probe_media_file,
    resolve_audio_inputs,
)


class TestAudioTranscriberToolkit(unittest.TestCase):
    def test_hardware_detection(self):
        hw = detect_hardware_profile()
        self.assertGreaterEqual(hw.logical_cores, 1)
        self.assertGreaterEqual(hw.physical_cores, 1)
        self.assertIn(hw.recommended_device, ("cpu", "cuda", "rocm", "directml"))

    def test_enhance_audio_fast_bounds_and_nan_safety(self):
        sr = 16000
        t = np.linspace(0, 3.0, sr * 3, dtype=np.float32)
        quiet_tone = 0.01 * np.sin(2 * np.pi * 440.0 * t)
        quiet_tone[100] = np.nan
        quiet_tone[200] = np.inf
        enhanced = enhance_audio_fast(quiet_tone.copy(), sr=sr)
        self.assertEqual(enhanced.dtype, np.float32)
        self.assertEqual(len(enhanced), len(quiet_tone))
        self.assertTrue(np.all(np.isfinite(enhanced)))
        self.assertLessEqual(float(np.max(np.abs(enhanced))), 0.96)
        self.assertGreater(float(np.max(np.abs(enhanced))), 0.10)

    def test_multi_format_audio_and_video_decoding(self):
        sr = 48000
        t = np.linspace(0, 1.5, int(sr * 1.5), dtype=np.float32)
        tone = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16)

        with tempfile.TemporaryDirectory() as tmp:
            for ext, fmt, codec in [
                (".wav", "wav", "pcm_s16le"),
                (".mp3", "mp3", "libmp3lame"),
                (".m4a", "ipod", "aac"),
                (".flac", "flac", "flac"),
                (".ogg", "ogg", "libopus"),
                (".mp4", "mp4", "aac"),
            ]:
                fpath = os.path.join(tmp, f"sample{ext}")
                with av.open(fpath, "w", format=fmt) as out:
                    v_stream = None
                    if ext == ".mp4":
                        v_stream = out.add_stream("mpeg4", rate=15)
                        v_stream.width = 160
                        v_stream.height = 120
                        v_stream.pix_fmt = "yuv420p"
                    a_stream = out.add_stream(codec, rate=sr)
                    a_stream.layout = "mono"
                    if v_stream is not None:
                        for _ in range(15):
                            img = np.zeros((120, 160, 3), dtype=np.uint8)
                            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
                            for pkt in v_stream.encode(vf):
                                out.mux(pkt)
                        for pkt in v_stream.encode(None):
                            out.mux(pkt)
                    af = av.AudioFrame.from_ndarray(tone.reshape(1, -1), format="s16", layout="mono")
                    af.sample_rate = sr
                    for pkt in a_stream.encode(af):
                        out.mux(pkt)
                    for pkt in a_stream.encode(None):
                        out.mux(pkt)

                info = probe_media_file(fpath)
                self.assertGreaterEqual(info.audio_streams, 1)
                audio_16k, _, corrupt = load_and_resample_audio(fpath, sampling_rate=16000)
                self.assertEqual(audio_16k.dtype, np.float32)
                self.assertEqual(corrupt, 0)
                self.assertGreater(len(audio_16k), 20000)

            # Verify non-media files are ignored by resolve_audio_inputs
            open(os.path.join(tmp, "readme.txt"), "w").close()
            resolved = resolve_audio_inputs([os.path.join(tmp, "*")])
            self.assertEqual(len(resolved), 6)

    def test_auto_executive_summary_docx_generation(self):
        segments = [
            {"start": 0.0, "end": 12.4, "text": "Welcome to the architecture review covering multi-format audio transcription and signal processing."},
            {"start": 12.5, "end": 28.0, "text": "High-pass filtering and block-strided automatic gain control improve far-field speech recognition accuracy."},
            {"start": 28.5, "end": 45.0, "text": "Next steps include deploying the GPU batch pipeline across our recording archives."},
        ]
        blocks = group_transcript_segments(segments)
        timings = {
            "file_size_mb": 14.2,
            "container_info": "MP4 [aac, 48000 Hz, 2 ch]",
            "audio_duration_sec": 45.0,
            "speech_duration_sec": 42.0,
            "decode_sec": 0.12,
            "enhance_sec": 0.03,
            "model_load_sec": 0.40,
            "inference_sec": 1.25,
            "postprocess_sec": 0.01,
            "deliverables_sec": 0.05,
            "total_wall_sec": 1.86,
            "speedup_x_rt": 24.19,
            "rtf": 0.0413,
            "decode_pct": 6.5,
            "enhance_pct": 1.6,
            "model_load_pct": 21.5,
            "inference_pct": 67.2,
            "postprocess_pct": 0.5,
        }
        with tempfile.TemporaryDirectory() as tmp:
            docx_out = os.path.join(tmp, "Executive-Report.docx")
            build_auto_docx_report(
                output_docx_path=docx_out,
                audio_path="/recordings/design_review.mp4",
                segments=segments,
                grouped_blocks=blocks,
                timings=timings,
                hardware_summary="CPU: 8 physical / 16 logical cores",
            )
            self.assertTrue(os.path.exists(docx_out))
            self.assertGreater(os.path.getsize(docx_out), 5000)

    def test_transcriber_engine_init_and_model_loader_imports(self):
        engine = TranscriberEngine(model_size="base.en", device="cpu", compute_type="int8")
        self.assertIsNotNone(engine.hardware)

    def test_web_app_security_hardening(self):
        import http.client
        import json
        import threading
        from audio_transcriber.gui import create_web_server

        server, port, token = create_web_server(port=0)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # 1. GET / succeeds with valid Host and embeds token
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("GET", "/")
            r = conn.getresponse()
            body = r.read().decode("utf-8")
            self.assertEqual(r.status, 200)
            self.assertIn(token, body)

            # 2. DNS rebinding (invalid Host header) rejected with 403
            conn.request("GET", "/", headers={"Host": "evil.example.com"})
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 403)

            # 3. Missing CSRF token on /api/status rejected with 403
            conn.request("GET", "/api/status")
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 403)

            # 4. Valid CSRF token on /api/info returns 200
            conn.request("GET", "/api/info", headers={"X-ADTT-Token": token})
            r = conn.getresponse()
            info = json.loads(r.read().decode("utf-8"))
            self.assertEqual(r.status, 200)
            self.assertEqual(len(info["models"]), 5)

            # 5. Arbitrary file read & open blocked by allowlist with 403
            conn.request(
                "POST",
                "/api/read-file",
                body=json.dumps({"path": __file__}),
                headers={"X-ADTT-Token": token, "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 403)

            conn.request(
                "POST",
                "/api/open-path",
                body=json.dumps({"path": __file__}),
                headers={"X-ADTT-Token": token, "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 403)

            # 6. Malformed JSON & missing inputs return 400
            conn.request(
                "POST",
                "/api/run",
                body="{bad-json",
                headers={"X-ADTT-Token": token, "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 400)

            conn.request(
                "POST",
                "/api/run",
                body=json.dumps({"inputs": []}),
                headers={"X-ADTT-Token": token, "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 400)
        finally:
            server.shutdown()
            server.server_close()

    def test_offline_llm_summarizer_and_executive_docx(self):
        import json
        import docx
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        from audio_transcriber.summarizer import (
            ExecutiveSummarizer,
            LLMConfig,
            _validate_local_url,
            build_manual_prompt_markdown,
        )

        # 1. Offline privacy guard rejects remote URLs
        with self.assertRaises(ValueError):
            _validate_local_url("https://api.openai.com/v1")

        # 2. Mock local Ollama server returning fenced JSON
        mock_payload = {
            "report_title": "System Architecture & Signal Processing Executive Review",
            "subtitle": "AGC Filter Tuning, Batch Throughput & Deployment Plan",
            "conversation_type": "Engineering Design Review",
            "participants": ["Alex Rivera (Systems Lead)", "Jordan Patel (DSP Engineer)"],
            "primary_topics": ["Far-Field Speech AGC", "Multi-Worker CPU Scaling", "Offline Report Generation"],
            "executive_summary_paragraphs": [
                "Alex Rivera and Jordan Patel reviewed the end-to-end audio transcription and signal processing pipeline to improve far-field speech intelligibility and batch throughput.",
                "Benchmarks confirmed that 130 Hz high-pass filtering paired with 50 ms block-RMS AGC boosts quiet voices while holding temporary memory under 8 MB across multi-hour recordings.",
            ],
            "core_takeaway_title": "CORE ENGINEERING CONCLUSION",
            "core_takeaway_body": "Block-vectorized AGC plus multi-worker INT8 CTranslate2 achieves 25x real-time CPU throughput with zero cloud dependency.",
            "thematic_sections": [
                {
                    "heading": "Front-End Audio Conditioning",
                    "time_window": "00:00:00 – 00:00:30",
                    "summary": "Reviewed low-frequency rumble suppression and dynamic range normalization.",
                    "bullets": [
                        {"prefix": "High-Pass Filter: ", "detail": "Strips 130 Hz HVAC noise prior to RMS gain scaling [00:12]."},
                    ],
                }
            ],
            "key_facts_and_entities": [
                {"category": "Technical Metric", "item": "Peak AGC RAM", "details": "< 8 MB per 60-second chunk"},
                {"category": "Throughput", "item": "CPU Batch Speed", "details": "25.0x Real-Time on INT8"},
            ],
            "action_items": [
                {"action": "Deploy updated offline executive summary pipeline", "owner": "Jordan Patel", "next_step": "Complete unit tests and tag v2.3.0"},
            ],
        }

        pulled_models = []

        class MockOllama(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/api/tags":
                    body = json.dumps({"models": [{"name": m} for m in pulled_models]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req_data = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/api/pull":
                    pulled_models.append(req_data.get("name", "qwen2.5:3b"))
                    ndjson = (
                        json.dumps({"status": "downloading", "completed": 500_000_000, "total": 1_000_000_000}) + "\n"
                        + json.dumps({"status": "success"}) + "\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.end_headers()
                    self.wfile.write(ndjson)
                    return
                resp_obj = {"message": {"content": "```json\n" + json.dumps(mock_payload) + "\n```"}}
                body = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), MockOllama)
        port = srv.server_port
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            segments = [
                {"start": 0.0, "end": 12.0, "text": "Welcome to the signal processing design review covering AGC filtering."},
                {"start": 12.5, "end": 28.0, "text": "Block-RMS AGC keeps temporary RAM under 8 MB while achieving 25x real-time throughput."},
            ]
            summarizer = ExecutiveSummarizer(
                config=LLMConfig(backend="ollama", model="qwen2.5:3b", base_url=f"http://127.0.0.1:{port}"),
                log_fn=lambda _: None,
            )
            report = summarizer.synthesize("design_review.mp4", segments, duration_sec=30.0)
            self.assertIn("qwen2.5:3b", pulled_models)
            self.assertIsNotNone(report)
            self.assertEqual(report.report_title, "System Architecture & Signal Processing Executive Review")
            self.assertEqual(len(report.executive_summary_paragraphs), 2)
            self.assertEqual(len(report.key_facts_and_entities), 2)
            self.assertEqual(len(report.action_items), 1)

            # Verify gold-standard Executive Summary .docx rendering
            blocks = group_transcript_segments(segments)
            timings = {
                "file_size_mb": 10.0, "container_info": "MP4 [aac]", "audio_duration_sec": 30.0,
                "speech_duration_sec": 28.0, "decode_sec": 0.1, "enhance_sec": 0.02,
                "model_load_sec": 0.5, "inference_sec": 1.0, "postprocess_sec": 0.01,
                "summarize_sec": 1.2, "deliverables_sec": 0.05, "total_wall_sec": 2.88,
                "speedup_x_rt": 10.4, "rtf": 0.096, "decode_pct": 3.5, "enhance_pct": 0.7,
                "model_load_pct": 17.4, "inference_pct": 34.7, "postprocess_pct": 0.3,
                "summarize_pct": 41.7,
            }
            with tempfile.TemporaryDirectory() as tmp:
                out_docx = os.path.join(tmp, "Exec-Summary.docx")
                build_auto_docx_report(
                    output_docx_path=out_docx,
                    audio_path="/recordings/design_review.mp4",
                    segments=segments,
                    grouped_blocks=blocks,
                    timings=timings,
                    hardware_summary="CPU INT8",
                    executive_summary=report,
                    include_raw_transcript=False,
                )
                doc = docx.Document(out_docx)
                full_text = "\n".join(p.text for p in doc.paragraphs)
                self.assertIn("System Architecture & Signal Processing Executive Review", full_text)
                self.assertIn("1. Executive Summary", full_text)
                self.assertIn("2. Thematic & Chronological Discussion Breakdown", full_text)
                self.assertIn("3. Key Entities, Technical Figures, Costs & References", full_text)
                self.assertIn("4. Action Items, Decisions & Next Steps", full_text)
                self.assertNotIn("Appendix B. Full Time-Indexed Transcript", full_text)

                # Verify manual prompt bundle generator
                md = build_manual_prompt_markdown("design_review.mp4", segments)
                self.assertIn("qwen2.5:7b", md)
                self.assertIn("llama3.2:3b", md)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()

