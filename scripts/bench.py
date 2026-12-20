#!/usr/bin/env python3
"""Reproducible benchmark driver for the ARM64 matmul kernels.

Runs the compiled harness (see scripts/build_all.sh) over a fixed matrix of
algorithms, sizes and thread counts. Every invocation is appended verbatim to
logs/raw_<suite>.txt and one CSV row is appended per configuration to
logs/results_<suite>.csv and logs/results_all.csv, parsed from the RESULT (and
optional Check) lines printed by matmul. Standard library only.

Typical use:
  scripts/build_all.sh
  scripts/bench.py --suite all --logdir ../matmul-materials/logs/<run_id>
"""
import argparse
import csv
import datetime
import os
import platform
import re
import shlex
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LABELS = {
    0: "V0 naive (upstream, -O2)",
    1: "upstream: transposed B (i-j-k)",
    3: "upstream: sdot_8 (auto-vec)",
    4: "upstream: sdot_1 (no hints)",
    6: "Accelerate cblas_sgemm (reference)",
    8: "V1 i-k-j loop interchange",
    9: "V2 V1 + cache blocking",
    10: "V3 V2 + packing + NEON 8x8",
    11: "V4 V3 + 8x12 + k-unroll x4 + prefetch",
    12: "V5 V4 multi-thread (P-cores)",
    13: "V6 INT8 SDOT quantised (1 thread)",
    14: "V7 V6 multi-thread (P-cores)",
}

RESULT_RE = re.compile(r"RESULT\s+(.*)")
CHECK_RE = re.compile(
    r"Check:\s+rel_fro=([0-9.eE+-]+)\s+max_abs=([0-9.eE+-]+)\s+(?:bad=(\d+)\s+)?(PASS|FAIL)"
)
CSV_COLS = [
    "suite", "tag", "algo", "label", "n", "threads", "warmup", "runs",
    "wall_median_s", "wall_mean_s", "wall_std_s", "wall_min_s", "cpu_median_s",
    "rate_g_median", "central", "rel_fro", "max_abs", "check", "env_note", "run_id",
]


class Bench:
    def __init__(self, logdir, run_id):
        self.logdir = os.path.abspath(logdir)
        os.makedirs(self.logdir, exist_ok=True)
        self.run_id = run_id
        self.count = 0

    def raw(self, suite, header, text):
        with open(os.path.join(self.logdir, "raw_%s.txt" % suite), "a", encoding="utf-8") as f:
            f.write("### %s\n%s\n\n" % (header, text))

    def append_csv(self, row):
        for name in ("results_%s.csv" % row["suite"], "results_all.csv"):
            path = os.path.join(self.logdir, name)
            new = not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=CSV_COLS)
                if new:
                    w.writeheader()
                w.writerow({k: row.get(k, "") for k in CSV_COLS})

    def exec(self, suite, tag, cmd, env_extra=None, cwd=REPO):
        self.count += 1
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        out = (p.stdout or "") + (p.stderr or "")
        hdr = "$ %s%s   [rc=%d, %.2fs, %s]" % (
            (" ".join("%s=%s" % kv for kv in sorted((env_extra or {}).items())) + " ") if env_extra else "",
            " ".join(shlex.quote(c) for c in cmd), p.returncode, dt, tag)
        self.raw(suite, hdr, out.rstrip())
        sys.stderr.write("[%3d] %-12s %-38s rc=%d %.2fs\n" % (self.count, suite, tag, p.returncode, dt))
        return p.returncode, out


def parse_result(out):
    m = RESULT_RE.search(out)
    if not m:
        return {}
    d = {}
    for tok in m.group(1).split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            d[k] = v
    return d


def parse_check(out):
    m = CHECK_RE.search(out)
    if not m:
        return {}
    return {"rel_fro": m.group(1), "max_abs": m.group(2), "check": m.group(4)}


def run_bench(b, suite, tag, binary, algo, n, threads=None, reps=5, warmup=1,
              check=False, env_extra=None, note="", label=None):
    cmd = [binary if os.path.isabs(binary) else os.path.join(REPO, binary),
           "-n", str(n), "-a", str(algo)]
    if threads is not None:
        cmd += ["-t", str(threads)]
    cmd += ["-r", str(reps), "-w", str(warmup)]
    if check:
        cmd += ["-c"]
    rc, out = b.exec(suite, tag, cmd, env_extra=env_extra)
    res = parse_result(out)
    chk = parse_check(out)
    row = {
        "suite": suite, "tag": tag, "algo": algo,
        "label": label if label is not None else LABELS.get(algo, ""),
        "n": n, "threads": res.get("threads", threads if threads is not None else ""),
        "warmup": res.get("warmup", warmup), "runs": res.get("runs", reps),
        "wall_median_s": res.get("wall_median_s", ""), "wall_mean_s": res.get("wall_mean_s", ""),
        "wall_std_s": res.get("wall_std_s", ""), "wall_min_s": res.get("wall_min_s", ""),
        "cpu_median_s": res.get("cpu_median_s", ""), "rate_g_median": res.get("rate_g_median", ""),
        "central": res.get("central", ""), "rel_fro": chk.get("rel_fro", ""),
        "max_abs": chk.get("max_abs", ""), "check": chk.get("check", ""),
        "env_note": note, "run_id": b.run_id,
    }
    if rc != 0 or not res:
        row["check"] = "ERROR(rc=%d)" % rc
    b.append_csv(row)
    return row


def suite_env(b):
    cmds = [
        ["sw_vers"],
        ["uname", "-a"],
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        ["sysctl", "hw.model", "hw.ncpu", "hw.memsize", "hw.perflevel0.physicalcpu",
         "hw.perflevel1.physicalcpu", "hw.perflevel0.name", "hw.perflevel1.name",
         "hw.perflevel0.l1icachesize", "hw.perflevel0.l1dcachesize", "hw.perflevel0.l2cachesize",
         "hw.perflevel1.l1icachesize", "hw.perflevel1.l1dcachesize", "hw.perflevel1.l2cachesize",
         "hw.cachelinesize", "hw.pagesize", "hw.optional.arm.FEAT_DotProd",
         "hw.optional.arm.FEAT_I8MM", "hw.optional.arm.FEAT_SVE", "hw.optional.arm.FEAT_SME"],
        ["clang", "--version"],
        ["python3", "--version"],
        ["git", "rev-parse", "HEAD"],
        ["git", "log", "--oneline", "-20"],
        ["git", "status", "--short"],
    ]
    lines = ["run_id: %s" % b.run_id,
             "started_local: %s" % datetime.datetime.now().isoformat(timespec="seconds"),
             "host_python: %s %s" % (platform.platform(), platform.machine()),
             "build_flags: matmul.c [-g -Wall -Wc++-compat -O2]; kernels/*.c [-g -Wall -Wextra -O3 -mcpu=native]",
             ""]
    for cmd in cmds:
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        lines.append("$ " + " ".join(cmd))
        lines.append((p.stdout or "") + (p.stderr or ""))
    text = "\n".join(lines)
    with open(os.path.join(b.logdir, "env.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    b.raw("env", "environment", text)
    sys.stderr.write("[env] wrote env.txt\n")


def suite_correctness(b):
    rc, out = b.exec("correctness", "test_correctness", [os.path.join(REPO, "tests/test_correctness")])
    with open(os.path.join(b.logdir, "correctness.txt"), "w", encoding="utf-8") as f:
        f.write(out)
    return rc == 0


def suite_calib(b):
    rc, out = b.exec("calib", "tools/calibrate 5", [os.path.join(REPO, "tools/calibrate"), "5"])
    with open(os.path.join(b.logdir, "calibration.txt"), "w", encoding="utf-8") as f:
        f.write(out)
    path = os.path.join(b.logdir, "calibration.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "threads", "level", "size_kb", "value", "per_thread", "run_id"])
        for line in out.splitlines():
            if not line.startswith("CAL "):
                continue
            parts = line.split()
            name = parts[1]
            kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
            w.writerow([name, kv.get("threads", ""), kv.get("level", ""), kv.get("size_kb", ""),
                        kv.get("value", ""), kv.get("per_thread", ""), b.run_id])
    return rc == 0


def suite_control(b):
    # Flags-only control: upstream matmul.c compiled with -O3 -mcpu=native.
    for n, reps in ((512, 3), (1024, 3), (2048, 3)):
        run_bench(b, "control", "naive_o3_n%d" % n, "bin/matmul_o3", 0, n, reps=reps, warmup=1,
                  note="matmul.c compiled -O3 -mcpu=native",
                  label="control: naive, -O3 -mcpu=native")
        run_bench(b, "control", "a3_o3_n%d" % n, "bin/matmul_o3", 3, n, reps=5, warmup=1,
                  note="matmul.c compiled -O3 -mcpu=native",
                  label="control: upstream sdot_8, -O3 -mcpu=native")


def suite_accel(b):
    # System BLAS reference (Accelerate may use the SME matrix coprocessor).
    for n in (512, 1024, 2048):
        run_bench(b, "accel", "accel_1t_n%d" % n, "bin/matmul_accel", 6, n, reps=5, warmup=1,
                  env_extra={"VECLIB_MAXIMUM_THREADS": "1"}, note="VECLIB_MAXIMUM_THREADS=1",
                  label="Accelerate cblas_sgemm, 1 thread (reference)")
        run_bench(b, "accel", "accel_default_n%d" % n, "bin/matmul_accel", 6, n, reps=5, warmup=1,
                  note="Accelerate default threading",
                  label="Accelerate cblas_sgemm, default threads (reference)")


def suite_main(b):
    n = 2048
    for algo in (0, 1, 3, 4):
        run_bench(b, "main", "a%d_n%d" % (algo, n), "bin/matmul", algo, n, reps=3, warmup=1)
    for algo in (8, 9, 10, 11, 12, 13, 14):
        run_bench(b, "main", "a%d_n%d" % (algo, n), "bin/matmul", algo, n, reps=5, warmup=1)
    run_bench(b, "main", "a12_t10_n2048", "bin/matmul", 12, 2048, threads=10, reps=5, warmup=1,
              label="V5 V4 multi-thread (10 threads, all cores)")
    run_bench(b, "main", "a14_t10_n2048", "bin/matmul", 14, 2048, threads=10, reps=5, warmup=1,
              label="V7 V6 multi-thread (10 threads, all cores)")
    # In-harness -c check of every ARM64 kernel at n=512
    for algo in (8, 9, 10, 11, 12, 13, 14):
        run_bench(b, "main", "check_a%d_n512" % algo, "bin/matmul", algo, 512, reps=1, warmup=0,
                  check=True, label="check (n=512): " + LABELS[algo])


def suite_sweep(b):
    sizes = (256, 512, 1024, 2048, 4096)
    for n in sizes:
        for algo in (0, 1, 3, 4):
            if n == 4096:
                continue  # naive/upstream scalar kernels are too slow to repeat at 4096
            reps = 3 if algo in (0, 1, 4) else 5
            run_bench(b, "sweep", "sweep_a%d_n%d" % (algo, n), "bin/matmul", algo, n, reps=reps, warmup=1)
        for algo in (8, 9, 10, 11, 12, 13, 14):
            run_bench(b, "sweep", "sweep_a%d_n%d" % (algo, n), "bin/matmul", algo, n, reps=5, warmup=1)


def suite_threads(b):
    for n in (1024, 2048):
        for algo in (12, 14):
            for t in (1, 2, 3, 4, 5, 6, 8, 10):
                run_bench(b, "threads", "threads_a%d_t%d_n%d" % (algo, t, n), "bin/matmul", algo, n,
                          threads=t, reps=5, warmup=1,
                          label="%s, T=%d" % ("V5 FP32" if algo == 12 else "V7 INT8", t))


SUITES = {
    "env": suite_env,
    "correctness": suite_correctness,
    "calib": suite_calib,
    "control": suite_control,
    "accel": suite_accel,
    "main": suite_main,
    "sweep": suite_sweep,
    "threads": suite_threads,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="all", help="one of: all, " + ", ".join(SUITES))
    ap.add_argument("--logdir", required=True, help="directory for raw logs and CSV files")
    ap.add_argument("--run-id", default=None, help="run identifier (default: timestamp)")
    args = ap.parse_args()
    run_id = args.run_id or datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    b = Bench(args.logdir, run_id)
    names = list(SUITES) if args.suite == "all" else [s.strip() for s in args.suite.split(",")]
    for name in names:
        if name not in SUITES:
            ap.error("unknown suite: %s" % name)
    for name in names:
        sys.stderr.write("=== suite %s ===\n" % name)
        SUITES[name](b)
    sys.stderr.write("done: %d commands, logs in %s\n" % (b.count, b.logdir))


if __name__ == "__main__":
    main()
