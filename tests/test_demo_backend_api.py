#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Integration tests for FastAPI /api/v1/* routes using TestClient."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from demo.backend.config import ALL_MODEL_ORDER, Settings
from demo.backend.main import create_app


class TestDemoBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        settings = Settings(modal_endpoint_url="")
        cls.app = create_app(settings=settings)
        cls.client = TestClient(cls.app)

    def test_health_and_config_endpoints(self) -> None:
        health = self.client.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)
        h_data = health.json()
        self.assertEqual(h_data["status"], "ok")
        self.assertEqual(h_data["benchmark_samples_loaded"], 300)
        self.assertTrue(h_data["metrics_loaded"])

        cfg = self.client.get("/api/v1/config")
        self.assertEqual(cfg.status_code, 200)
        c_data = cfg.json()
        self.assertEqual(len(c_data["models"]), 9)
        self.assertEqual(len(c_data["presets"]), 3)
        self.assertEqual(c_data["soft_band"], {"min": 30, "max": 90})

    def test_compare_offline_returns_core_and_gamma_sweep_models(self) -> None:
        resp = self.client.post(
            "/api/v1/compare",
            json={
                "instruction": "Explain alignment tax",
                "force_offline": True,
                "include_gamma_sweep": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["mode"], "offline_fallback")
        self.assertEqual(set(data["outputs"].keys()), set(ALL_MODEL_ORDER))
        self.assertIn("repetition_4gram_pct", data["outputs"]["ppo_ptx"])
        self.assertIn("band_status", data["outputs"]["lc_ppo_ptx"])

    def test_compare_rejects_blank_instruction_with_422(self) -> None:
        resp = self.client.post(
            "/api/v1/compare",
            json={"instruction": "    "},
        )
        self.assertEqual(resp.status_code, 422)

    def test_samples_list_filter_and_detail(self) -> None:
        listed = self.client.get("/api/v1/samples", params={"limit": 5})
        self.assertEqual(listed.status_code, 200)
        l_data = listed.json()
        self.assertEqual(len(l_data["items"]), 5)
        self.assertGreater(l_data["total"], 0)
        self.assertTrue(len(l_data["categories"]) > 0)

        first_id = l_data["items"][0]["id"]
        detail = self.client.get(f"/api/v1/samples/{first_id}")
        self.assertEqual(detail.status_code, 200)
        d_data = detail.json()
        self.assertEqual(d_data["matched_sample_id"], first_id)
        self.assertIsNotNone(d_data["reference_output"])

    def test_unknown_sample_id_and_missing_figure_return_404(self) -> None:
        self.assertEqual(self.client.get("/api/v1/samples/khong-ton-tai-999").status_code, 404)
        self.assertEqual(self.client.get("/api/v1/figures/missing.png").status_code, 404)
        self.assertEqual(self.client.get("/api/v1/figures/..%2Fmetrics_summary.json").status_code, 404)

    def test_metrics_and_figure_serving(self) -> None:
        resp = self.client.get("/api/v1/metrics")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["alignment_tax_analysis"]["tax_recovery_pct"], 98.42)
        self.assertIn("ppo_ptx", data["repetition_4gram_pct"])
        self.assertGreaterEqual(len(data["figures"]), 6)

        first_fig_url = data["figures"][0]["url"]
        img = self.client.get(first_fig_url)
        self.assertEqual(img.status_code, 200)
        self.assertEqual(img.headers["content-type"], "image/png")

    def test_cors_headers_allow_vite_dev_origin(self) -> None:
        preflight = self.client.options(
            "/api/v1/compare",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(preflight.status_code, 200)
        self.assertEqual(preflight.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_spa_blocks_sibling_directory_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist_dir = root / "dist"
            dist_dir.mkdir()
            (dist_dir / "index.html").write_text("<html>SPA_INDEX</html>", encoding="utf-8")

            sibling_secret_dir = root / "dist_secrets"
            sibling_secret_dir.mkdir()
            (sibling_secret_dir / "secret.txt").write_text("TOP_SECRET_LEAK", encoding="utf-8")

            app = create_app(settings=Settings(modal_endpoint_url="", frontend_dist_dir=dist_dir))
            client = TestClient(app)
            resp = client.get("/..%2Fdist_secrets%2Fsecret.txt")
            self.assertNotIn("TOP_SECRET_LEAK", resp.text)


if __name__ == "__main__":
    unittest.main()
