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
    def test_nightly_reuses_the_same_build_in_every_vllm_job(self):
        import yaml

        nightly = yaml.safe_load((ROOT / ".github/workflows/hcu-nightly-test.yml").read_text(encoding="utf-8"))
        jobs = nightly["jobs"]
        self.assertNotIn("sglang_ref", json.dumps(jobs["image"]))
        self.assertEqual(jobs["sglang-ref"]["if"], "inputs.hosts != 'vllm'")
        self.assertEqual(jobs["vllm-build"]["needs"], ["image"])
        build = jobs["vllm-build"]
        self.assertEqual(build["if"], "inputs.hosts != 'sglang'")
        self.assertEqual(build["runs-on"], "hygon-build")
        self.assertIn("actions/upload-artifact@v4", [s.get("uses") for s in build["steps"]])
        self.assertEqual(json.dumps(build).count("bash packaging/build.sh"), 1)
        self.assertIn("vllm-build", jobs["notify"]["needs"])
        for name in ("lane", "l15", "l2", "comm", "readiness", "observe", "parallel"):
            jid = "vllm-" + name
            job = jobs[jid]
            self.assertIn("vllm-build", job["needs"])
            self.assertIn(jid, jobs["notify"]["needs"])
            self.assertNotIn("bash packaging/build.sh", json.dumps(job))
            for key in ("artifact", "source_commit", "l0_commit", "source_tree", "wheel_digest"):
                self.assertIn("needs.vllm-build.outputs." + key, json.dumps(job))
            if name != "lane":
                self.assertIs(job["with"]["nightly"], True)
                self.assertEqual(job["uses"], "./.github/workflows/vllm-validation.yml")
                self.assertIn("== 'dual'", job["if"])
        for jid in ("l15", "l2"):
            self.assertNotIn("vllm-build", jobs[jid]["needs"])
            self.assertIn("sglang-ref", jobs[jid]["needs"])

    def test_parallel_suite_reserves_pair_and_never_replaces_single_card_l2(self):
        import yaml

        workflow = yaml.safe_load((ROOT / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8"))
        job = workflow["jobs"]["validate"]
        for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            self.assertIn("inputs.suite == 'parallel'", job["env"][key])
            self.assertIn("'0,1'", job["env"][key])
        self.assertIn("inputs.suite == 'parallel'", job["runs-on"])
        self.assertIn("'hygon-bw1100-4card'", job["runs-on"])
        soft = [s for s in job["steps"] if "continue-on-error" in s]
        self.assertEqual({s["id"] for s in soft}, {"extended", "parallel"})
        self.assertTrue(all(s["continue-on-error"] == "${{ inputs.nightly }}" for s in soft))
        parallel = next(s for s in soft if s["id"] == "parallel")
        self.assertIn('--devices "$HIP_VISIBLE_DEVICES"', parallel["run"])
        self.assertIn("vllm_parallel_models.json", parallel["run"])
        self.assertTrue(any("--devices 0 --out results/vllm-l2" in s.get("run", "") for s in job["steps"]))

    def test_optional_results_and_missing_evidence_are_visible_on_card(self):
        from ci import feishu_notify as notify

        good = {"verdict": "PASS", "items": {"tp2": "PASS", "ep2": "PASS"}}
        gates = {"tp2": dict.fromkeys((k for k, _ in notify.GATES), "PASS"),
                 "ep2": dict.fromkeys((k for k, _ in notify.GATES), "PASS")}
        needs = {"vllm-parallel": {"result": "success", "outputs": {
            "summary": json.dumps(good), "models": json.dumps(gates)}}}
        for raw in ("", "bad", "[]", "{}", json.dumps({"verdict": "FAIL", "items": {"q25": "PASS"}})):
            needs["vllm-observe"] = {"result": "success", "outputs": {"summary": raw}}
            results = notify.job_results(needs)
            self.assertEqual(results["vllm-observe"], "failure")
            self.assertEqual(notify.overall(results, needs)[1], "red")
            card = json.dumps(notify.build_card(needs, results, *notify.overall(results, needs)), ensure_ascii=False)
            self.assertEqual(card.count("**ep2**"), 1)
            self.assertNotIn("全部通过", card)
        del needs["vllm-observe"]
        self.assertEqual(notify.overall(notify.job_results(needs), needs)[1], "green")

    def test_wheel_digest_binds_both_files_and_rejects_extra_wheels(self):
        import shutil

        if shutil.which("bash") is None:
            self.skipTest("wheel digest requires Bash")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ci").mkdir()
            (root / "packaging").mkdir()
            shutil.copy(ROOT / "ci/vllm_wheel_digest.sh", root / "ci")
            def digest():
                return subprocess.run(["bash", "ci/vllm_wheel_digest.sh", "."], cwd=root,
                                      capture_output=True, text=True, timeout=10)
            native = root / "sgl_kernel-v1.whl"
            native.write_bytes(b"native")
            self.assertEqual(digest().returncode, 0)  # single distribution release
            (root / "packaging/build.sh").touch()
            self.assertNotEqual(digest().returncode, 0)
            adapter = root / "hcu_adapter-v1.whl"
            adapter.write_bytes(b"python")
            original = digest()
            self.assertEqual(original.returncode, 0, original.stderr)
            self.assertRegex(original.stdout.strip(), "^[0-9a-f]{64}$")
            native.write_bytes(b"changed")
            self.assertNotEqual(digest().stdout, original.stdout)
            native.write_bytes(b"native")
            adapter.write_bytes(b"changed")
            self.assertNotEqual(digest().stdout, original.stdout)
            (root / "sgl_kernel-extra.whl").touch()
            self.assertNotEqual(digest().returncode, 0)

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

    def test_pr_vllm_jobs_bind_l0_and_build_and_keep_extra_suites_manual(self):
        pr = (ROOT/".github/workflows/pr-hcu-test.yml").read_text(encoding="utf-8")
        validation = (ROOT/".github/workflows/vllm-validation.yml").read_text(encoding="utf-8")
        self.assertIn("source_commit: ${{ steps.checkout.outputs.commit }}", pr)
        self.assertIn("ref: ${{ needs.build.outputs.source_commit }}", pr.split("  vllm-lane:")[1])
        self.assertIn('[[ "$L0_COMMIT" == "$BUILT_COMMIT" ]]', pr)
        for job in ("vllm-l15", "vllm-extended"):
            block = pr.split(f"  {job}:\n")[1].split("\n  vllm-")[0]
            self.assertIn("l0-commit: ${{ needs.l0.outputs.source_commit }}", block)
            self.assertIn("source-commit: ${{ needs.build.outputs.source_commit }}", block)
        manual = pr.split("  vllm-extended:")[1]
        self.assertIn("github.event_name == 'workflow_dispatch'", manual)
        for suite in ("vllm-comm", "vllm-readiness", "vllm-observe"):
            self.assertIn(suite, manual)
            self.assertIn(suite, validation)
        self.assertIn('[[ "$L0_COMMIT" == "$SOURCE_COMMIT" ]]', validation)
        self.assertIn("!startsWith(inputs.lane, 'vllm')", pr)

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
                                        capture_output=True, text=True, timeout=10,
                                        env={**os.environ, "GIT_CONFIG_GLOBAL": str(root/"isolated.gitconfig")})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Git tree mismatch", result.stderr)

    @unittest.skipUnless(os.name == "posix", "CI installation requires Bash")
    def test_build_subprocess_trusts_only_this_checkout_with_foreign_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"checkout with spaces"
            (root/"ci").mkdir(parents=True)
            (root/"packaging").mkdir()
            script = root/"ci/vllm_validation_install.sh"
            script.write_text((ROOT/"ci/vllm_validation_install.sh").read_text())
            (root/"packaging/build.sh").write_text(
                "set -e\npython3 - <<'PY'\nimport subprocess\n"
                "subprocess.check_call(['git', 'status', '--porcelain'])\n"
                "subprocess.check_call(['git', 'describe', '--always'])\n"
                "print('SCM_NESTED_GIT_OK')\nPY\nexit 86\n")
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "-c", "user.name=CI", "-c", "user.email=ci@example.test",
                            "commit", "-qm", "fixture"], check=True)
            env = {**os.environ, "GIT_CONFIG_GLOBAL": str(Path(temp)/"isolated.gitconfig"),
                   "GIT_CONFIG_NOSYSTEM": "1", "GIT_TEST_ASSUME_DIFFERENT_OWNER": "1", "GIT_CONFIG_COUNT": "0"}
            env.pop("GIT_CONFIG_PARAMETERS", None)
            probe = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                   env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(probe.returncode, 128)
            self.assertIn("dubious ownership", probe.stderr)
            result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=10)
            # The fixture exits before wheel installation: only the nested SCM calls run.
            self.assertEqual(result.returncode, 86, result.stdout+result.stderr)
            self.assertIn("SCM_NESTED_GIT_OK", result.stdout)
            entries = subprocess.check_output(["git", "config", "--global", "--get-all", "safe.directory"],
                                              env=env, text=True).splitlines()
            self.assertEqual(entries, [str(root.resolve())])
            other = Path(temp)/"other-checkout"
            subprocess.run(["git", "init", "-q", str(other)], check=True)
            probe = subprocess.run(["git", "-C", str(other), "status", "--porcelain"],
                                   env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(probe.returncode, 128)


if __name__ == "__main__":
    unittest.main()
