"""
Project Cumulative Verification Test Runner.
Executes Modules 0 through 10 in isolated subprocesses to guarantee clean memory
and prevent cross-module PyTorch CPU allocator heap fragmentation.
"""

import sys
import os
import subprocess
import time
import shutil

MODULES = [
    "tests.test_module0",
    "tests.test_module1",
    "tests.test_module2",
    "tests.test_module3",
    "tests.test_module4",
    "tests.test_module5",
    "tests.test_module6",
    "tests.test_module7",
    "tests.test_module8",
    "tests.test_module9",
    "tests.test_module10"
]


def run_all():
    print("=" * 70)
    print("Secure_MIP Cumulative Verification Suite (Modules 0 to 10)")
    print("=" * 70)

    total_suites = len(MODULES)
    passed_suites = 0
    start_time = time.perf_counter()

    for mod_name in MODULES:
        print(f"\n[*] Running {mod_name}...")
        t0 = time.perf_counter()
        
        # Clean temporary test runs directory before each run
        shutil.rmtree("tests/.tmp_test_runs", ignore_errors=True)
        os.makedirs("tests/.tmp_test_runs", exist_ok=True)

        res = subprocess.run(
            [sys.executable, "-m", "unittest", mod_name, "-v"],
            capture_output=True,
            text=True
        )
        elapsed = time.perf_counter() - t0

        # Print test output
        print(res.stdout)
        if res.stderr:
            print(res.stderr)

        if res.returncode == 0:
            passed_suites += 1
            print(f"    -> Result: PASSED in {elapsed:.2f}s")
        else:
            print(f"    -> Result: FAILED (code {res.returncode}) in {elapsed:.2f}s")

    # Final cleanup
    shutil.rmtree("tests/.tmp_test_runs", ignore_errors=True)
    total_elapsed = time.perf_counter() - start_time
    print("\n" + "=" * 70)
    print(f"CUMULATIVE TEST SUITE SUMMARY: {passed_suites}/{total_suites} SUITES PASSED")
    print(f"Total Time: {total_elapsed:.2f}s")
    print("=" * 70)

    if passed_suites < total_suites:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    run_all()

