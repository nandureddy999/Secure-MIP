"""
Unit and Integration Verification Suite for Module 10 (Final Evaluation and Research Report).
Verifies:
1. Deliverables existence and non-zero size.
2. Comprehensive coverage of all 11 scientific research questions (RQ1-RQ11).
3. Summary PNG figure validity and visual metadata.
4. Scientific and empirical consistency across modules.
5. Reproducibility parameters and environment metadata.
6. Clinical boundaries, risk limitations, and research prototype disclaimers.
7. Programmatic execution of the report generator.
"""

import unittest
import os
import sys
import json
from pathlib import Path
from PIL import Image

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from src.evaluation.research_report import generate_final_research_report, ResearchReportGenerator


class TestModule10Evaluation(unittest.TestCase):
    """Test suite validating Module 10 deliverables and scientific integrity."""

    @classmethod
    def setUpClass(cls):
        cls.root_dir = Path(__file__).resolve().parent.parent
        cls.output_dir = cls.root_dir / "outputs" / "reports"
        cls.metrics_json_path = cls.output_dir / "final_evaluation_metrics.json"
        cls.report_md_path = cls.output_dir / "FINAL_RESEARCH_REPORT.md"
        cls.summary_png_path = cls.output_dir / "final_research_summary.png"

        # Ensure deliverables are generated
        if not (cls.metrics_json_path.exists() and cls.report_md_path.exists() and cls.summary_png_path.exists()):
            generate_final_research_report(output_dir=cls.output_dir)

        # Load metrics json
        with open(cls.metrics_json_path, "r", encoding="utf-8") as f:
            cls.metrics_data = json.load(f)

        # Load markdown report
        with open(cls.report_md_path, "r", encoding="utf-8") as f:
            cls.report_md_content = f.read()

    def test_01_report_deliverables_exist_and_non_empty(self):
        """Verify all three final deliverables exist and have non-zero file size."""
        self.assertTrue(self.metrics_json_path.exists(), "final_evaluation_metrics.json missing")
        self.assertGreater(self.metrics_json_path.stat().st_size, 5000, "JSON metrics file is too small")

        self.assertTrue(self.report_md_path.exists(), "FINAL_RESEARCH_REPORT.md missing")
        self.assertGreater(self.report_md_path.stat().st_size, 5000, "Markdown report file is too small")

        self.assertTrue(self.summary_png_path.exists(), "final_research_summary.png missing")
        self.assertGreater(self.summary_png_path.stat().st_size, 50000, "Summary PNG figure is too small")

    def test_02_all_11_research_questions_covered(self):
        """Verify all 11 scientific research questions (RQ1-RQ11) are answered."""
        rqs = self.metrics_data.get("research_questions", {})
        expected_rqs = [f"RQ{i}" for i in range(1, 12)]

        for rq in expected_rqs:
            self.assertIn(rq, rqs, f"Missing {rq} in final_evaluation_metrics.json")
            rq_entry = rqs[rq]
            self.assertIn("question", rq_entry)
            self.assertIn("verdict", rq_entry)
            self.assertIn("empirical_finding", rq_entry)
            self.assertIn("key_metrics", rq_entry)

            # Check presence in Markdown report
            self.assertIn(f"### {rq}:", self.report_md_content, f"Missing section for {rq} in FINAL_RESEARCH_REPORT.md")

    def test_03_png_figure_validity(self):
        """Verify that final_research_summary.png is a valid, readable PNG image."""
        with Image.open(self.summary_png_path) as img:
            self.assertEqual(img.format, "PNG", "Expected PNG image format")
            w, h = img.size
            self.assertGreaterEqual(w, 1000, "Summary image width should be at least 1000px")
            self.assertGreaterEqual(h, 800, "Summary image height should be at least 800px")

    def test_04_scientific_consistency_across_modules(self):
        """Verify quantitative assertions match underlying experimental findings."""
        rqs = self.metrics_data["research_questions"]

        # RQ1: Letterboxing vs baseline
        self.assertIn("Exp_D_Acc", rqs["RQ1"]["key_metrics"])
        self.assertGreaterEqual(rqs["RQ1"]["key_metrics"]["Exp_D_Acc"], 0.88)

        # RQ2: Distortion elimination
        self.assertGreater(rqs["RQ2"]["key_metrics"]["direct_resize_distortion_pct"], 20.0)
        self.assertLess(rqs["RQ2"]["key_metrics"]["letterbox_distortion_pct"], 1.0)

        # RQ3: U-Net segmentation degradation
        self.assertLess(rqs["RQ3"]["key_metrics"]["Exp_C_MCC"], rqs["RQ3"]["key_metrics"]["Exp_A_MCC"])

        # RQ4: Pneumonia opacification retraction
        self.assertLess(rqs["RQ4"]["key_metrics"]["coverage_difference_pct"], -20.0)

        # RQ7: NSGA-II decision threshold
        self.assertAlmostEqual(rqs["RQ7"]["key_metrics"]["optimal_decision_threshold"], 0.570, places=2)

        # RQ10: 100% quarantine success rate
        self.assertEqual(rqs["RQ10"]["key_metrics"]["quarantine_success_rate"], 1.0)
        self.assertEqual(rqs["RQ10"]["key_metrics"]["attacks_intercepted"], 12)

    def test_05_reproducibility_and_environment_metadata(self):
        """Verify reproducibility metadata is recorded."""
        env = self.metrics_data["telemetry"]["environment"]
        self.assertIn("os", env)
        self.assertIn("python_version", env)
        self.assertIn("torch_version", env)
        self.assertIn("seed", env)
        self.assertEqual(env["seed"], [42, 43, 44])

    def test_06_clinical_risk_boundary_and_disclaimer(self):
        """Verify the mandatory clinical safety and regulatory disclaimer is prominently included."""
        self.assertIn("RESEARCH PROTOTYPE DISCLAIMER — NOT FOR CLINICAL USE", self.report_md_content)
        self.assertIn("FDA 510(k)", self.report_md_content)
        self.assertIn("CE mark", self.report_md_content)

    def test_07_programmatic_report_generator_execution(self):
        """Verify programmatic execution via generate_final_research_report."""
        res = generate_final_research_report(output_dir=self.output_dir)
        self.assertIn("json_path", res)
        self.assertIn("png_path", res)
        self.assertIn("report_path", res)
        self.assertTrue(Path(res["json_path"]).exists())


if __name__ == "__main__":
    unittest.main()
