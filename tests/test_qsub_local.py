"""Offline subprocess tests for scripts/pbs/qsub_local.sh (Local PBS Runner)."""

import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
QSUB_LOCAL = REPO_ROOT / "scripts" / "pbs" / "qsub_local.sh"


def make_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def make_fake_mpirun(bin_dir: Path, log_path: Path) -> Path:
    script = f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> {str(log_path)!r}
exit 0
"""
    return make_executable(bin_dir / "mpirun", script)


def base_env(bin_dir: Path, extra: dict | None = None) -> dict:
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    for key in (
        "PBS_O_WORKDIR",
        "PBS_NODEFILE",
        "PBS_JOBID",
        "PBS_JOBNAME",
        "LAUNCHER",
        "MODULES",
        "ONE_RANK_PER_NODE",
    ):
        env.pop(key, None)
    if extra:
        env.update(extra)
    return env


def parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


class TestQsubLocal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.bin_dir = self.tmp / "bin"
        self.bin_dir.mkdir()
        self.workdir = self.tmp / "work"
        self.workdir.mkdir()
        self.mpirun_log = self.tmp / "mpirun.log"
        make_fake_mpirun(self.bin_dir, self.mpirun_log)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def run_qsub(
        self, args: list[str], extra_env: dict | None = None, cwd: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(QSUB_LOCAL), *args],
            cwd=str(cwd or self.workdir),
            env=base_env(self.bin_dir, extra_env),
            text=True,
            capture_output=True,
            timeout=20,
        )

    def test_help_exits_zero(self) -> None:
        res = self.run_qsub(["--help"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Usage", res.stdout)

    def test_directive_parsing_and_default_env(self) -> None:
        script = self.tmp / "sample.pbs"
        script.write_text(
            """#!/usr/bin/env bash
# comment line
#PBS -N my_job
#PBS -j oe
#PBS -l select=2:ncpus=4:mpiprocs=1+1:ncpus=4:mpiprocs=0

echo "PBS_JOBNAME=$PBS_JOBNAME"
echo "PBS_JOBID=$PBS_JOBID"
echo "PBS_O_WORKDIR=$PBS_O_WORKDIR"
echo "PBS_NODEFILE=$PBS_NODEFILE"
echo "NODEFILE_LINES=$(wc -l < "$PBS_NODEFILE")"
echo "NODEFILE_HOSTS=$(sort -u "$PBS_NODEFILE" | tr '\\n' ',')"
echo "ONE_RANK_PER_NODE=${ONE_RANK_PER_NODE-<UNSET>}"
echo "MODULES=${MODULES-<UNSET>}"
echo "LAUNCHER=$LAUNCHER"
#PBS -N ignored_after_code
#PBS -l select=99:mpiprocs=1
echo "stderr_line" >&2
""",
            encoding="utf-8",
        )
        res = self.run_qsub([str(script)])
        self.assertEqual(res.returncode, 0, res.stderr)

        kv = parse_kv(res.stdout)
        self.assertEqual(kv["PBS_JOBNAME"], "my_job")
        self.assertTrue(kv["PBS_JOBID"].startswith("local_"))
        self.assertEqual(kv["PBS_O_WORKDIR"], str(self.workdir))
        self.assertEqual(kv["NODEFILE_LINES"], "2")
        self.assertEqual(kv["NODEFILE_HOSTS"], "localhost,")
        self.assertEqual(kv["ONE_RANK_PER_NODE"], "0")
        self.assertEqual(kv["MODULES"], "")
        if os.geteuid() == 0:
            self.assertEqual(
                kv["LAUNCHER"], "mpirun --allow-run-as-root --oversubscribe -np 2"
            )
        else:
            self.assertEqual(kv["LAUNCHER"], "mpirun --oversubscribe -np 2")
        self.assertIn("stderr_line", res.stdout)

        self.assertFalse(Path(kv["PBS_NODEFILE"]).exists())

        log_file = self.workdir / f"my_job.o{kv['PBS_JOBID']}"
        self.assertTrue(log_file.exists())
        self.assertEqual(log_file.read_text(encoding="utf-8"), res.stdout)

    def test_directive_scanning_stops_at_first_executable_line(self) -> None:
        script = self.tmp / "stop_scan.pbs"
        script.write_text(
            """#!/usr/bin/env bash

# leading comment
#PBS -N header_name
#PBS -l select=2:mpiprocs=1

true
#PBS -N after_code
#PBS -l select=9:mpiprocs=1
echo "PBS_JOBNAME=$PBS_JOBNAME"
echo "NP=$(wc -l < "$PBS_NODEFILE")"
""",
            encoding="utf-8",
        )
        res = self.run_qsub([str(script)])
        self.assertEqual(res.returncode, 0, res.stderr)
        kv = parse_kv(res.stdout)
        self.assertEqual(kv["PBS_JOBNAME"], "header_name")
        self.assertEqual(kv["NP"], "2")

    def test_nonzero_exit_code_propagated_not_masked_by_tee(self) -> None:
        for code in (7, 42):
            with self.subTest(exit_code=code):
                script = self.tmp / f"fail_{code}.pbs"
                script.write_text(
                    f"""#!/usr/bin/env bash
echo "failing with {code}"
echo "PBS_NODEFILE=$PBS_NODEFILE"
exit {code}
""",
                    encoding="utf-8",
                )
                res = self.run_qsub([str(script)])
                self.assertEqual(res.returncode, code)
                kv = parse_kv(res.stdout)
                self.assertFalse(Path(kv["PBS_NODEFILE"]).exists())
                self.assertIn(f"failing with {code}", res.stdout)

    def test_select_np_for_repo_and_synthetic_specs(self) -> None:
        cases = [
            ("paper_n1", REPO_ROOT / "scripts/pbs/paper_n1.pbs", 1),
            ("paper_n2", REPO_ROOT / "scripts/pbs/paper_n2.pbs", 2),
            ("paper_n3", REPO_ROOT / "scripts/pbs/paper_n3.pbs", 3),
            ("paper_a100", REPO_ROOT / "scripts/pbs/paper_a100.pbs", 1),
            ("example_job", REPO_ROOT / "scripts/pbs/example_job.pbs", 2),
        ]
        for name, path, expected_np in cases:
            with self.subTest(script=name):
                select_lines = [
                    line
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.startswith("#PBS -l select=")
                ]
                self.assertEqual(len(select_lines), 1)
                probe = self.tmp / f"probe_{name}.pbs"
                probe.write_text(
                    f'#!/usr/bin/env bash\n{select_lines[0]}\nwc -l < "$PBS_NODEFILE"\n',
                    encoding="utf-8",
                )
                res = self.run_qsub([str(probe)])
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(res.stdout.strip(), str(expected_np))

        # Synthetic specs matching 2-slot and 8-slot select expressions plus defaults.
        synthetic_cases = [
            (
                "two_slot_vnodes",
                "1:ncpus=4:mpiprocs=1:mem=8gb:ngpus=1:vnode=compute-1-0[0]+1:ncpus=4:mpiprocs=1:mem=8gb:ngpus=1:vnode=compute-1-1[0]",
                2,
            ),
            (
                "eight_slot_mixed",
                "1:host=compute-0-2:ncpus=32:mpiprocs=3:ngpus=1:mem=28gb+1:host=compute-3-6:ncpus=24:mpiprocs=3:ngpus=1:mem=6gb+1:vnode=compute-1-0[0]:ncpus=64:mpiprocs=2:ngpus=1:mem=32gb",
                8,
            ),
            ("omitted_count", "host=compute-0-2:mpiprocs=2", 2),
            ("omitted_mpiprocs", "3:ncpus=4", 3),
            ("mixed_zero", "2:ncpus=4+1:ncpus=4:mpiprocs=0", 2),
            ("leading_zero_mpiprocs", "1:ncpus=8:mpiprocs=08", 8),
        ]
        for name, spec, expected_np in synthetic_cases:
            with self.subTest(spec=name):
                probe = self.tmp / f"probe_{name}.pbs"
                probe.write_text(
                    f'#!/usr/bin/env bash\n#PBS -l select={spec}\nwc -l < "$PBS_NODEFILE"\n',
                    encoding="utf-8",
                )
                res = self.run_qsub([str(probe)])
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(res.stdout.strip(), str(expected_np))

    def test_cli_l_override_and_invalid_select_rejected(self) -> None:
        script = self.tmp / "override.pbs"
        script.write_text(
            '#!/usr/bin/env bash\n#PBS -l select=1:mpiprocs=1\nwc -l < "$PBS_NODEFILE"\n',
            encoding="utf-8",
        )
        res = self.run_qsub(["-l", "select=4:ncpus=2:mpiprocs=1", str(script)])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout.strip(), "4")

        # Attached -l<resource> form
        res_attached = self.run_qsub(["-lselect=3:mpiprocs=1", str(script)])
        self.assertEqual(res_attached.returncode, 0, res_attached.stderr)
        self.assertEqual(res_attached.stdout.strip(), "3")

        bad_specs = [
            "",
            "0:mpiprocs=1",
            "1:mpiprocs=0",
            "abc:mpiprocs=1",
            "-2:mpiprocs=1",
            "1:mpiprocs=xyz",
            "1:mpiprocs=1+",
            "1:mpiprocs=1++1:mpiprocs=1",
        ]
        for bad in bad_specs:
            with self.subTest(bad_select=bad):
                res_bad = self.run_qsub(["-l", f"select={bad}", str(script)])
                self.assertNotEqual(res_bad.returncode, 0)
                self.assertTrue(res_bad.stderr.strip())

    def test_v_flags_preserve_colons_spaces_equals_and_bare_inheritance(self) -> None:
        script = self.tmp / "vars.pbs"
        script.write_text(
            """#!/usr/bin/env bash
printf 'BENCHES=%s\\n' "$BENCHES"
printf 'CONFIGS=%s\\n' "$CONFIGS"
printf 'MSG=%s\\n' "$MSG"
printf 'EQ=%s\\n' "$EQ"
printf 'INHERITED=%s\\n' "${INHERITED-<UNSET>}"
printf 'MISSING=%s\\n' "${MISSING-<UNSET>}"
printf 'ATTACHED=%s\\n' "$ATTACHED"
printf 'MODULES=%s\\n' "$MODULES"
printf 'ONE_RANK_PER_NODE=%s\\n' "$ONE_RANK_PER_NODE"
""",
            encoding="utf-8",
        )
        res = self.run_qsub(
            [
                "-v",
                "BENCHES=his:lu,CONFIGS=dynamic_threshold:dynamic_profiled",
                "-v",
                "MSG=hello world,EQ=a=b,INHERITED,MISSING",
                "-vATTACHED=yes",
                "-v",
                "MODULES=gnu13 openmpi5,ONE_RANK_PER_NODE=1",
                str(script),
            ],
            extra_env={"INHERITED": "from_env"},
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        kv = parse_kv(res.stdout)
        self.assertEqual(kv["BENCHES"], "his:lu")
        self.assertEqual(kv["CONFIGS"], "dynamic_threshold:dynamic_profiled")
        self.assertEqual(kv["MSG"], "hello world")
        self.assertEqual(kv["EQ"], "a=b")
        self.assertEqual(kv["INHERITED"], "from_env")
        self.assertEqual(kv["MISSING"], "<UNSET>")
        self.assertEqual(kv["ATTACHED"], "yes")
        self.assertEqual(kv["MODULES"], "gnu13 openmpi5")
        self.assertEqual(kv["ONE_RANK_PER_NODE"], "1")

    def test_job_name_log_path_modes_and_join_flags(self) -> None:
        script = self.tmp / "custom_name.pbs"
        script.write_text(
            """#!/usr/bin/env bash
echo "name=$PBS_JOBNAME"
echo "err_out" >&2
""",
            encoding="utf-8",
        )

        # Default job name strips .pbs suffix
        res_default = self.run_qsub(["-o", "logs/nested/run.out", "-j", "oe", str(script)])
        self.assertEqual(res_default.returncode, 0, res_default.stderr)
        self.assertIn("name=custom_name", res_default.stdout)
        nested_log = self.workdir / "logs/nested/run.out"
        self.assertTrue(nested_log.exists())
        self.assertEqual(nested_log.read_text(encoding="utf-8"), res_default.stdout)
        self.assertIn("err_out", res_default.stdout)

        # -o pointing to a directory places <job_name>.o<job_id> inside it
        log_dir = self.workdir / "out_dir"
        log_dir.mkdir()
        res_dir = self.run_qsub(
            ["-N", "override_job", "-o", str(log_dir), "-jeo", "-v", "PBS_JOBID=j123", str(script)]
        )
        self.assertEqual(res_dir.returncode, 0, res_dir.stderr)
        dir_log = log_dir / "override_job.oj123"
        self.assertTrue(dir_log.exists())
        self.assertEqual(dir_log.read_text(encoding="utf-8"), res_dir.stdout)
        self.assertIn("name=override_job", res_dir.stdout)

        # Trailing slash creates directory if absent
        res_slash = self.run_qsub(
            ["-Noverride2", "-o", "new_dir/", "-v", "PBS_JOBID=j456", str(script)]
        )
        self.assertEqual(res_slash.returncode, 0, res_slash.stderr)
        self.assertTrue((self.workdir / "new_dir/override2.oj456").exists())

        # Double-dash before script path
        weird_script = self.tmp / "-weird.pbs"
        weird_script.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        res_dd = self.run_qsub(["-N", "dashjob", "--", str(weird_script)])
        self.assertEqual(res_dd.returncode, 0, res_dd.stderr)
        self.assertEqual(res_dd.stdout.strip(), "ok")

    def test_launcher_override_and_conditional_allow_run_as_root(self) -> None:
        script = self.tmp / "launcher.pbs"
        script.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$LAUNCHER"\n', encoding="utf-8")

        # Caller env LAUNCHER override respected
        res_env = self.run_qsub([str(script)], extra_env={"LAUNCHER": "custom_mpi -n 1"})
        self.assertEqual(res_env.returncode, 0, res_env.stderr)
        self.assertEqual(res_env.stdout.strip(), "custom_mpi -n 1")

        # -v LAUNCHER=... override respected
        res_v = self.run_qsub(["-v", "LAUNCHER=alt_mpi -np 1", str(script)])
        self.assertEqual(res_v.returncode, 0, res_v.stderr)
        self.assertEqual(res_v.stdout.strip(), "alt_mpi -np 1")

        # Non-root id omits --allow-run-as-root
        nonroot_bin = self.tmp / "nonroot_bin"
        nonroot_bin.mkdir()
        make_executable(nonroot_bin / "id", "#!/usr/bin/env bash\necho 1000\n")
        res_nonroot = self.run_qsub(
            ["-l", "select=2:mpiprocs=1", str(script)],
            extra_env={"PATH": f"{nonroot_bin}:{self.bin_dir}:{os.environ.get('PATH', '')}"},
        )
        self.assertEqual(res_nonroot.returncode, 0, res_nonroot.stderr)
        self.assertEqual(res_nonroot.stdout.strip(), "mpirun --oversubscribe -np 2")

        # Root id adds --allow-run-as-root
        root_bin = self.tmp / "root_bin"
        root_bin.mkdir()
        make_executable(root_bin / "id", "#!/usr/bin/env bash\necho 0\n")
        res_root = self.run_qsub(
            ["-l", "select=2:mpiprocs=1", str(script)],
            extra_env={"PATH": f"{root_bin}:{self.bin_dir}:{os.environ.get('PATH', '')}"},
        )
        self.assertEqual(res_root.returncode, 0, res_root.stderr)
        self.assertEqual(
            res_root.stdout.strip(), "mpirun --allow-run-as-root --oversubscribe -np 2"
        )

    def test_walltime_ignored_by_default_and_enforced_with_flag(self) -> None:
        script = self.tmp / "sleep_job.pbs"
        script.write_text(
            """#!/usr/bin/env bash
#PBS -l walltime=00:00:01
sleep 2
echo "finished"
""",
            encoding="utf-8",
        )
        # Default ignores #PBS -l walltime=00:00:01
        res_default = self.run_qsub([str(script)])
        self.assertEqual(res_default.returncode, 0, res_default.stderr)
        self.assertIn("finished", res_default.stdout)

        # --enforce-walltime triggers timeout exit code 124
        long_script = self.tmp / "sleep_long.pbs"
        long_script.write_text(
            """#!/usr/bin/env bash
#PBS -l walltime=00:00:01
sleep 5
echo "should_not_finish"
""",
            encoding="utf-8",
        )
        res_enforced = self.run_qsub(["--enforce-walltime", str(long_script)])
        self.assertEqual(res_enforced.returncode, 124)

        # CLI -l walltime=1 (integer seconds) overrides longer directive walltime
        override_wt = self.tmp / "override_wt.pbs"
        override_wt.write_text(
            """#!/usr/bin/env bash
#PBS -l walltime=01:00:00
sleep 5
echo "should_not_finish"
""",
            encoding="utf-8",
        )
        res_int = self.run_qsub(["--enforce-walltime", "-l", "walltime=1", str(override_wt)])
        self.assertEqual(res_int.returncode, 124)

        # MM:SS format enforced
        res_mmss = self.run_qsub(["--enforce-walltime", "-l", "walltime=00:01", str(override_wt)])
        self.assertEqual(res_mmss.returncode, 124)

        # Malformed walltime rejected only when --enforce-walltime is set
        res_bad = self.run_qsub(["--enforce-walltime", "-l", "walltime=bad", str(override_wt)])
        self.assertNotEqual(res_bad.returncode, 0)
        self.assertTrue(res_bad.stderr.strip())

    def test_v_does_not_collide_with_runner_shell_namespace(self) -> None:
        script = self.tmp / "ns_isolation.pbs"
        script.write_text(
            """#!/usr/bin/env bash
printf 'more=%s\\n' "${more-<UNSET>}"
printf 'FOO=%s\\n' "${FOO-<UNSET>}"
printf 'tmp_nodefile=%s\\n' "${tmp_nodefile-<UNSET>}"
printf 'log_path=%s\\n' "${log_path-<UNSET>}"
printf 'np=%s\\n' "${np-<UNSET>}"
printf 'PBS_NODEFILE=%s\\n' "$PBS_NODEFILE"
printf 'NODEFILE_LINES=%s\\n' "$(wc -l < "$PBS_NODEFILE")"
""",
            encoding="utf-8",
        )
        sentinel = self.tmp / "sentinel_keep_me"
        sentinel.write_text("keep", encoding="utf-8")
        expected_log = self.workdir / "runner.log"
        res = self.run_qsub(
            [
                "-l",
                "select=2:mpiprocs=1",
                "-o",
                str(expected_log),
                "-v",
                f"more=0,FOO=1,tmp_nodefile={sentinel},log_path=/does/not/exist,np=99",
                str(script),
            ]
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        kv = parse_kv(res.stdout)
        self.assertEqual(kv["more"], "0")
        self.assertEqual(kv["FOO"], "1")
        self.assertEqual(kv["tmp_nodefile"], str(sentinel))
        self.assertEqual(kv["log_path"], "/does/not/exist")
        self.assertEqual(kv["np"], "99")
        self.assertEqual(kv["NODEFILE_LINES"], "2")
        self.assertTrue(sentinel.exists(), "runner EXIT trap must not delete user -v tmp_nodefile")
        self.assertFalse(Path(kv["PBS_NODEFILE"]).exists(), "runner must clean up real PBS_NODEFILE")
        self.assertTrue(expected_log.exists())
        self.assertEqual(expected_log.read_text(encoding="utf-8"), res.stdout)

    def test_tee_failure_not_masked_when_job_succeeds(self) -> None:
        script = self.tmp / "ok_job.pbs"
        script.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        fail_tee_bin = self.tmp / "fail_tee_bin"
        fail_tee_bin.mkdir()
        make_executable(fail_tee_bin / "tee", "#!/usr/bin/env bash\nexit 5\n")
        res = self.run_qsub(
            [str(script)],
            extra_env={"PATH": f"{fail_tee_bin}:{self.bin_dir}:{os.environ.get('PATH', '')}"},
        )
        self.assertEqual(res.returncode, 5)

    def test_mock_end_to_end_paper_n1_and_paper_n3(self) -> None:
        mock_root = self.tmp / "harmony_root"
        mock_pbs = mock_root / "scripts/pbs"
        mock_bin = mock_root / "bin"
        mock_pbs.mkdir(parents=True)
        mock_bin.mkdir(parents=True)

        # Copy unmodified PBS scripts into the temp HARMONY_ROOT.
        for name in ("job_env.sh", "paper_cases.sh", "paper_run.sh", "paper_n1.pbs", "paper_n3.pbs"):
            shutil.copy2(REPO_ROOT / "scripts/pbs" / name, mock_pbs / name)

        # Provide stub rank_wrapper.sh preserving the repo file's real mode (100644)
        # so the end-to-end test verifies paper_run.sh works without +x on rank_wrapper.sh.
        real_wrapper = REPO_ROOT / "scripts/pbs/rank_wrapper.sh"
        stub_wrapper = mock_pbs / "rank_wrapper.sh"
        stub_wrapper.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        shutil.copymode(real_wrapper, stub_wrapper)
        make_executable(mock_bin / "migration_profiler", "#!/usr/bin/env bash\nexit 0\n")

        # Simulated mpirun logs each invocation and writes dummy profile/timing output.
        make_executable(
            self.bin_dir / "mpirun",
            f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> {str(self.mpirun_log)!r}
prev=""
for arg in "$@"; do
    if [ "$prev" = "--timing-file" ]; then
        printf '0.42\\n' >> "$arg"
    fi
    if [ "$prev" = "migration_profiler" ] || [[ "$prev" == */migration_profiler ]]; then
        printf 'profile_ok\\n' > "$arg"
    fi
    prev="$arg"
done
exit 0
""",
        )

        for script_name, expected_np in (("paper_n1.pbs", 1), ("paper_n3.pbs", 3)):
            with self.subTest(script=script_name):
                self.mpirun_log.write_text("", encoding="utf-8")
                out_dir = self.tmp / f"results_{script_name}"
                res = self.run_qsub(
                    [
                        "-v",
                        f"HARMONY_ROOT={mock_root},BENCHES=lu,CONFIGS=off,RUNS=1,MONITOR=0,OUT_DIR={out_dir}",
                        str(mock_pbs / script_name),
                    ],
                    cwd=mock_root,
                )
                self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
                self.assertIn(f"Allocation: {expected_np} MPI ranks on 1 nodes", res.stdout)
                self.assertIn("run 1: 0.42 s", res.stdout)

                calls = self.mpirun_log.read_text(encoding="utf-8").splitlines()
                self.assertGreaterEqual(len(calls), 3)  # gpu check, profiler, benchmark run
                for call in calls:
                    self.assertIn(f"--oversubscribe -np {expected_np} ", call)
                    # Verify non-executable rank_wrapper.sh is invoked via bash.
                    self.assertIn(
                        f"--oversubscribe -np {expected_np} bash {stub_wrapper} ",
                        call,
                    )


if __name__ == "__main__":
    unittest.main()
