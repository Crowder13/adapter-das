# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import os
from pathlib import Path
import unittest
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


class WorkflowTests(unittest.TestCase):
    def test_nightly_has_separate_vllm_layers_and_model_input(self):
        text = (ROOT/".github/workflows/hcu-nightly-test.yml").read_text(encoding="utf-8")
        for value in ("  vllm-l15:", "  vllm-l2:", "vllm_l2_models:", "vllm-validation.yml"):
            self.assertIn(value, text)

    def test_pr_selects_upstream_not_model_servers(self):
        text = (ROOT/".github/workflows/pr-hcu-test.yml").read_text(encoding="utf-8")
        self.assertIn("  vllm-l15:", text)
        self.assertNotIn("  vllm-l2:", text)
        self.assertIn("source_tree: ${{ steps.stage.outputs.source_tree }}", text)
        self.assertIn("source-tree: ${{ needs.build.outputs.source_tree }}", text)
        self.assertIn("git rev-parse 'HEAD^{tree}'", text)

    def test_reusable_workflow_pins_upstream_and_runs_real_controllers(self):
        text = (ROOT/".github/workflows/vllm-validation.yml").read_text(encoding="utf-8")
        for value in ("workflow_call:", "vllm-project/vllm", "4ba787ec9959e566d3b587a796dff07673324da5",
                      "tools.vllm_upstream_gate", "tools.vllm_model_suite", "if: always()"):
            self.assertIn(value, text)
        self.assertNotIn("continue-on-error: true", text)

    def test_notifications_include_both_frameworks_and_keep_red_observations(self):
        spec = importlib.util.spec_from_file_location("vllm_notify_test", ROOT/"ci/feishu_notify.py")
        notify = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(notify)
        jobs = dict(notify.JOBS)
        self.assertIn("vllm-l15", jobs)
        self.assertIn("vllm-l2", jobs)
        needs = {"vllm-l15": {"result": "success", "outputs": {"summary": json.dumps({"items": {"norm": "FAIL"}})}}}
        details = notify.details_markdown(needs, notify.job_results(needs))
        self.assertIn("norm", details)
        self.assertNotIn("全部通过", details)
        self.assertIn("存在失败", notify.overall(notify.job_results(needs), needs)[0])

    @unittest.skipUnless(os.name == "posix", "CI installation requires Bash")
    def test_native_only_git_tree_drift_is_rejected_before_installation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"ci").mkdir()
            script = root/"ci/vllm_validation_install.sh"
            script.write_text((ROOT/"ci/vllm_validation_install.sh").read_text())
            (root/"native.cc").write_text("old")
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            def commit():
                subprocess.run(["git", "-C", str(root), "add", "."], check=True)
                subprocess.run(["git", "-C", str(root), "-c", "user.name=CI", "-c", "user.email=ci@example.test",
                                "commit", "-qm", "fixture"], check=True)
            commit()
            expected = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD^{tree}"], text=True).strip()
            (root/"native.cc").write_text("new")
            commit()
            for tree in (expected, ""):
                result = subprocess.run(["bash", str(script), "/missing-ci-wheels", tree],
                                        capture_output=True, text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Git tree mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main()
