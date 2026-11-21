"""Closed-loop Ramulator 2.1 sweep for the Phase 3 effective-bandwidth check (plan, Section 8, check 5).

For one unit of each DRAM technology of the model (an HBM3 and an HBM4 stack, a DDR5 DIMM, an LPDDR5 package), runs the
closed-loop frontend (closed_loop.cpp) with N requests of g bytes in flight and records the achieved bandwidth and
the mean request latency. Each channel has its own controller (FR-FCFS, open rows, all-bank refresh); consecutive
transactions go to consecutive channels (CacheLineInterleave). Runs where Ramulator 2.1 is built
(scripts/ramulator/setup.sh); standard library plus Ramulator's Python package.

Controller configuration (plan, Section 11, item 2): within a channel, addresses are mapped with MOP4CLXOR (four
consecutive transactions in one row, then the next pseudo-channel, bank group and bank, with the bank bits XORed with
the row), and each controller holds 64 reads per independent channel (128 for an HBM channel of two pseudo-channels).
With --default-controller, Ramulator's defaults are used instead (RoBaRaCoCh, 32 reads per controller), which cap an
HBM3 channel at about half of its bus bandwidth; that sweep is kept for comparison in closed_loop_default.csv.

Usage: python3 scripts/ramulator/sweep.py [--ramulator ~/ramulator2-main] [--default-controller] [--jobs 4]
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# name: (DRAM class, org preset, timing preset, controller class, channels per unit, unit, reads queued per controller)
STANDARDS = {
    "HBM3": ("HBM3", "HBM3_16Gb_8hi", "HBM3_6400Mbps", "HBM34", 16, "stack", 128),
    "HBM4": ("HBM4", "HBM4_32Gb_8Hi", "HBM4_8000Mbps", "HBM34", 32, "stack", 128),
    "DDR5": ("DDR5", "DDR5_16Gb_x8", "DDR5_4800AN", "GenericDDR", 2, "DIMM (two 32-bit subchannels)", 64),
    "LPDDR5": ("LPDDR5", "LPDDR5_16Gb_x16", "LPDDR5_6400", "LPDDR5", 4, "x64 package (four x16 channels)", 64),
}
DEFAULT_MAPPER, DEFAULT_QUEUE = "RoBaRaCoCh", 32  # Ramulator's defaults
MAPPER = "MOP4CLXOR"
IN_FLIGHT = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
REQUEST_BYTES = (32, 64, 256, 512, 1024, 4096, 16384, 65536)
TARGET_BYTES = 2**21  # bytes measured per run (after warm-up, with all N requests in flight)
MIN_REQUESTS = 400
MAX_REQUESTS = 4000
MAX_IN_FLIGHT_BYTES = 8 * 2**20  # N g above this is deep in the queue-overflow regime and slow to simulate: skipped
FIELDS = ["standard", "channels", "tx_bytes", "read_buffer", "in_flight", "request_bytes", "requests_measured",
          "tck_ns", "bandwidth_gb_s", "latency_ns"]


def build(ramulator, standard: str, n: int, g: int, requests: int, warmup: int, default: bool):
    dram_cls, org, timing, ctrl_cls, channels, _, queue = STANDARDS[standard]
    mapper, queue = (DEFAULT_MAPPER, DEFAULT_QUEUE) if default else (MAPPER, queue)

    def controller():
        dram = getattr(ramulator.dram, dram_cls)(org_preset=org, timing_preset=timing)
        return getattr(ramulator.controller, ctrl_cls)(
            dram=dram,
            read_buffer_size=queue,
            scheduler=ramulator.scheduler.FRFCFS(),
            row_policy=ramulator.row_policy.Open(),
            addr_mapper=getattr(ramulator.addr_mapper, mapper)(),
            refresh_manager=ramulator.refresh_manager.AllBank(),
        )

    frontend = ramulator.frontend.ClosedLoop(
        clock_ratio=1, in_flight=n, request_bytes=g, num_requests=warmup + requests + n, warmup=warmup, seed=1
    )
    memory = ramulator.memory_system.GenericDRAM(
        clock_ratio=1,
        controllers=[controller() for _ in range(channels)],
        channel_mapper=ramulator.channel_mapper.CacheLineInterleave(),
    )
    return ramulator.Simulation(frontend, memory), queue


def run(ramulator, standard: str, n: int, g: int, default: bool = False) -> dict:
    requests = max(2 * n, min(MAX_REQUESTS, max(MIN_REQUESTS, TARGET_BYTES // g)))
    warmup = max(requests // 10, n)
    sim, queue = build(ramulator, standard, n, g, requests, warmup, default)
    sim.run()
    fe = sim.stats["frontend"]
    tck = fe["tck_ns"]
    measured, cycles = fe["measured_requests"], fe["measured_cycles"]
    return {
        "standard": standard,
        "channels": STANDARDS[standard][4],
        "tx_bytes": fe["tx_bytes"],
        "read_buffer": queue,
        "in_flight": n,
        "request_bytes": g,
        "requests_measured": measured,
        "tck_ns": round(tck, 6),
        "bandwidth_gb_s": round(measured * g / (cycles * tck), 6),
        "latency_ns": round(fe["total_latency_cycles"] / measured * tck, 4),
    }


def sweep_standard(ramulator_dir: str, standard: str, part: str, default: bool) -> str:
    sys.path.insert(0, str(Path(ramulator_dir) / "python"))
    import ramulator

    with open(part, "w", newline="") as f:  # rows are written as they finish
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        for g in REQUEST_BYTES:
            for n in IN_FLIGHT:
                if n * g > MAX_IN_FLIGHT_BYTES:
                    continue
                try:
                    row = run(ramulator, standard, n, g, default)
                except RuntimeError as e:  # request size below the transaction size
                    print(f"{standard} N={n} g={g}: skipped ({e})", flush=True)
                    break
                w.writerow(row)
                f.flush()
                print(f"{standard:7s} N={n:5d} g={g:6d}  {row['bandwidth_gb_s']:9.2f} GB/s  "
                      f"{row['latency_ns']:9.1f} ns", flush=True)
    return part


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ramulator", default=str(Path.home() / "ramulator2-main"))
    p.add_argument("--default-controller", action="store_true", help="Ramulator's default mapping and queue size")
    p.add_argument("--out", default=None, help="default: data/ramulator/closed_loop.csv (closed_loop_default.csv "
                                                "with --default-controller)")
    p.add_argument("--standards", nargs="*", default=list(STANDARDS))
    p.add_argument("--jobs", type=int, default=4, help="standards simulated in parallel")
    args = p.parse_args()
    name = "closed_loop_default.csv" if args.default_controller else "closed_loop.csv"
    out = Path(args.out) if args.out else ROOT / "data" / "ramulator" / name
    out.parent.mkdir(parents=True, exist_ok=True)

    parts = [str(out.with_suffix(f".{s}.part")) for s in args.standards]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(sweep_standard, [args.ramulator] * len(parts), args.standards, parts,
                      [args.default_controller] * len(parts)))
    with out.open("w", newline="") as f:  # concatenated in the order of STANDARDS
        f.write(",".join(FIELDS) + "\n")
        for part in parts:
            f.write(Path(part).read_text())
            Path(part).unlink()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
