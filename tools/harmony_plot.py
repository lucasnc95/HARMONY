#!/usr/bin/env python3
"""Profiler graphs of HARMONY runs, drawn with gnuplot from execution reports.

The execution report is the JSON file written by the runtime when
Runtime::set_execution_report() is set (--execution-report FILE in the examples).

usage: harmony_plot.py REPORT [REPORT ...] [-o OUT_DIR] [--title TITLE]
                       [--label LABEL ...] [--format pdf,png]

  REPORT is an execution report (JSON) or a directory: all the reports in a
  directory are runs of one configuration. Give one --label per REPORT, in
  the order of the graphs, or none: the label then comes from the report,
  "<N> node(s): <balancing>", with the devices, hosts or application added
  when two different configurations would get the same label, and the
  configurations are ordered by number of nodes, then no balancing, static
  and dynamic.

  critical_path          time of the slowest device of every configuration
  devices                time of every device of every configuration
  intervals_<label>      time of every device in each iteration interval
  load_balancing         domain share of every device over the iterations

The time of a device is split in the same six parts in every graph and in the
text report of the runtime: what the device did (OpenCL kernels, OpenCL
copies) and what it waited for while idle (OpenCL, MPI halo exchange, other
MPI, host code).

Reports with the same label are runs of the same configuration: the graphs use
the run closest to the mean time ("run k": the number in the file name, as in
report_run3.json, or the position among the runs of the configuration).
"""
import argparse, json, math, os, re, statistics, subprocess, sys

CONF_LABEL = {"off": "No balancing", "static_threshold": "Static, threshold",
              "static_profiled": "Static, cost profile",
              "dynamic_threshold": "Dynamic, threshold",
              "dynamic_profiled": "Dynamic, cost profile"}

DEV_SHORT = [("A2000", "RTX A2000"), ("Opteron", "Opteron 6272"), ("Ada", "RTX 2000 Ada"),
             ("E5620", "Xeon E5620"), ("A100", "A100"), ("EPYC", "EPYC 7713")]
DEV_COLOR = {"RTX A2000": "#1f4e9c", "Opteron 6272": "#7fb2e5", "RTX 2000 Ada": "#b2182b",
             "Xeon E5620": "#f4a582", "A100": "#1b7837", "EPYC 7713": "#a6dba0"}
DEV_PALETTE = ["#1f4e9c", "#7fb2e5", "#b2182b", "#f4a582", "#1b7837", "#a6dba0",
               "#762a83", "#c2a5cf", "#8c510a", "#dfc27d", "#404040", "#bababa"]
HOST_SHORT = lambda h: (h or "?").split(".")[0]

# The six parts of the time of a device, in the order they are stacked
# (DeviceTimeBreakdown in the runtime). OpenCL in blues and aqua, MPI in red
# and amber, host code in violet; adjacent colors stay apart under color
# vision deficiencies.
TIME = [("opencl_kernels_s", "OpenCL kernels", "#1757ac"),
        ("opencl_copies_s", "OpenCL copies (halo, migration, result)", "#00b894"),
        ("wait_opencl_s", "Waiting for OpenCL (other devices, launches)", "#84b9f3"),
        ("wait_mpi_halo_s", "Waiting for MPI: halo exchange", "#ec4647"),
        ("wait_mpi_other_s", "Waiting for MPI: other (balancing, synchronization)", "#f2a600"),
        ("wait_host_s", "Waiting for host code (HARMONY, application)", "#6a4ce2")]

INK, INK2, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
FONT = "DejaVu Sans"
CHAR_IN = 0.0725  # mean width of a 9 pt character in inches
OUT = WORK = None
FORMATS = ["pdf", "png"]


def dev_short(name):
    for key, short in DEV_SHORT:
        if key in name:
            return short
    name = re.sub(r"\(R\)|\(TM\)|\(tm\)|@.*|CPU|Processor|Generation", "", name)
    name = re.sub(r"^(cpu|pthread)-[\w-]+-", "", name)
    for vendor in ("NVIDIA", "AMD", "Intel", "GeForce"):
        name = name.replace(vendor, "")
    return re.sub(r"\s+", " ", name).strip(" -")


def q(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def fmt_s(v):
    if v >= 100:
        return f"{v:.0f} s"
    if v >= 10:
        return f"{v:.1f} s"
    return f"{v:.2f} s"


def slug(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "run"


# ---------------------------------------------------------------- gnuplot

def run_gnuplot(name, body, width, height):
    """Render body to OUT/<name>.pdf and .png (same layout, 150 pixels per inch)."""
    script = os.path.join(WORK, name + ".gp")
    base = os.path.join(OUT, name)
    with open(script, "w") as f:
        f.write("set encoding utf8\n")
        if "pdf" in FORMATS:
            f.write(f'set terminal pdfcairo noenhanced color font "{FONT},9" size {width:.3f}in,{height:.3f}in\n')
            f.write(f'set output "{base}.pdf"\n{body}\nunset output\n')
        if "png" in FORMATS:
            # pngcairo sets fonts at 96 points per inch
            f.write(f'set terminal pngcairo noenhanced color font "{FONT},9" '
                    f'size {round(width * 150)},{round(height * 150)} fontscale {150 / 96:.4f} linewidth 1.5\n')
            f.write(f'set output "{base}.png"\n{body}\nunset output\n')
    r = subprocess.run(["gnuplot", script], capture_output=True, text=True)
    if r.returncode != 0 or "error" in r.stderr.lower():
        print("gnuplot:", name, r.stderr[-2000:], file=sys.stderr)
        return False
    return True


def datafile(name, rows):
    path = os.path.join(WORK, name)
    with open(path, "w") as f:
        for row in rows:
            f.write("\t".join(str(x) for x in row) + "\n")
    return path


def text_in(text, size=9):
    """Approximate width of text in inches."""
    return len(text) * CHAR_IN * size / 9


def bars_panel(tag, bars, xmax, percent, notes=None):
    """Stacked horizontal bars of the six parts, top to bottom.
    bars: [(label, {part: value})]. Returns gnuplot commands."""
    n = len(bars)
    rows = []
    for i, (_, vals) in enumerate(bars):
        left, row = 0.0, [n - 1 - i]
        for key, _, _ in TIME:
            v = max(float(vals.get(key, 0.0)), 0.0)
            row += [left, left + v]
            left += v
        rows.append(row + [left])
    path = datafile(tag + ".dat", rows)
    g = ["set style fill solid 1.0 border lc rgb '#ffffff'",
         f"set border 3 lc rgb '{AXIS}' lw 1",
         f"set grid xtics back lt 1 lc rgb '{GRID}' lw 1",
         f"set xtics nomirror out scale 0.4 tc rgb '{INK2}' font ',8'",
         "set ytics nomirror scale 0 tc rgb '%s' (%s)" % (
             INK, ", ".join(f"{q(lbl)} {n - 1 - i}" for i, (lbl, _) in enumerate(bars))),
         f"set yrange [-0.6:{n - 0.4}]",
         f"set xrange [0:{xmax:.6g}]",
         "set format x '%g %%'" if percent else "set format x '%g'"]
    if percent:
        g.append("set xtics 0,20,100")
    else:
        g.append("set xtics autofreq")
    if notes:
        for i, txt in enumerate(notes):
            g.append(f"set label {q(txt)} at {rows[i][-1]:.6g},{n - 1 - i} left offset 0.6,0 "
                     f"font ',8' tc rgb '{INK2}' front")
    tiny = xmax * 0.002
    parts = []
    for j, (key, _, color) in enumerate(TIME):
        if not any(r[2 + 2 * j] - r[1 + 2 * j] > tiny for r in rows):
            continue
        lo, hi = 2 + 2 * j, 3 + 2 * j
        parts.append(f"'{path}' using ((${hi}-${lo}) > {tiny:.6g} ? (${lo}+${hi})/2 : NaN):1:{lo}:{hi}:"
                     f"($1-0.34):($1+0.34) with boxxyerror lw 1 lc rgb '{color}' notitle")
    g.append("plot " + (", \\\n     ".join(parts) if parts else "NaN notitle"))
    g.append("unset label")
    return "\n".join(g) + "\n"


def legend(height_in, total_in):
    """The legend of the six parts, centered at the bottom of the figure."""
    g = ["unset border", "unset tics", "unset title", "unset xlabel", "unset ylabel", "unset grid", "unset label",
         "set lmargin at screen 0", "set rmargin at screen 1", "set bmargin at screen 0",
         f"set tmargin at screen {height_in / total_in:.6f}",
         "set xrange [0:1]", "set yrange [0:1]",
         f"set key at screen 0.5,{0.5 * height_in / total_in:.6f} center center vertical maxrows 3 Left reverse "
         f"samplen 1.6 spacing 1.25 width 2 font ',9' textcolor rgb '{INK}'"]
    g.append("plot " + ", \\\n     ".join(
        f"NaN with boxes fs solid 1.0 noborder lc rgb '{c}' title {q(lbl)}" for _, lbl, c in TIME))
    return "\n".join(g) + "\n"


def figure(name, title, panels, cols, width, bar_in, xmax, percent, xlabel=None, label_size=9, notes_in=0.0):
    """Panels of stacked bars in a grid, with the legend below.
    panels: [(title, bars, notes) or None], row by row. Every panel of a column
    has its plot area at the same x; every panel of a row, at the same y."""
    nrows = math.ceil(len(panels) / cols)
    grid = [panels[r * cols:(r + 1) * cols] for r in range(nrows)]
    head_in = 0.42 + 0.2 * title.count("\n")
    legend_in = 0.78
    rows_in = []
    for r, row in enumerate(grid):
        nb = max((len(p[1]) for p in row if p), default=1)
        has_title = any(p and p[0] for p in row)
        last = r == nrows - 1
        rows_in.append((0.34 if has_title else 0.08) + nb * bar_in + 0.26 + (0.22 if (xlabel and last) else 0.0) + 0.06)
    height = head_in + sum(rows_in) + legend_in
    label_in = []
    for c in range(cols):
        labels = [lbl for row in grid for p in row[c:c + 1] if p for lbl, _ in p[1]]
        label_in.append(max((text_in(l, label_size) for l in labels), default=0.5))
    g = [f"set multiplot title {q(title)} font ',11' textcolor rgb '{INK}'"]
    top = height - head_in
    for r, row in enumerate(grid):
        y_top = top - (0.34 if any(p and p[0] for p in row) else 0.08)
        nb = max((len(p[1]) for p in row if p), default=1)
        y_bottom = y_top - nb * bar_in
        for c, p in enumerate(row):
            if p is None:
                continue
            ptitle, bars, notes = p
            cx0 = width * c / cols
            cx1 = width * (c + 1) / cols
            x0 = cx0 + 0.2 + label_in[c]
            x1 = cx1 - 0.3 - (notes_in if notes else 0.0)
            # a panel with fewer bars keeps the bar height of its row
            y0 = y_top - len(bars) * bar_in
            g.append(f"set lmargin at screen {x0 / width:.6f}\nset rmargin at screen {x1 / width:.6f}")
            g.append(f"set tmargin at screen {y_top / height:.6f}\nset bmargin at screen {y0 / height:.6f}")
            g.append(f"set title {q(ptitle)} font ',10' textcolor rgb '{INK}'" if ptitle else "unset title")
            g.append(f"set xlabel {q(xlabel)} textcolor rgb '{INK2}' font ',9'" if (xlabel and r == nrows - 1)
                     else "unset xlabel")
            g.append(f"set ytics font ',{label_size}'")
            g.append(bars_panel(f"{name}_{r}_{c}", bars, xmax, percent, notes))
        top -= rows_in[r]
    g.append(legend(legend_in, height))
    g.append("unset multiplot")
    return run_gnuplot(name, "\n".join(g) + "\n", width, height)


# ---------------------------------------------------------------- reports

class Run:
    def __init__(self, path):
        with open(path) as f:
            self.r = json.load(f)
        if self.r.get("format") != "harmony-execution-report":
            sys.exit(f"{path}: not a HARMONY execution report")
        self.path = path
        self.wall = float(self.r["run"]["wall_s"])
        self.iterations = int(self.r["run"]["iterations"])
        self.devices = sorted(self.r["devices"], key=lambda d: d["index"])
        self.processes = sorted(self.r["processes"], key=lambda p: p["rank"])
        self.mode = (self.r.get("step") or {}).get("balancing", {}).get("mode", "off")
        self.hosts = []
        for p in self.processes:
            h = HOST_SHORT(p["host"])
            if h not in self.hosts:
                self.hosts.append(h)
        self.label = None
        self.number = 1

    def scenario(self):
        n = len(self.hosts)
        return f"{n} node{'s' if n != 1 else ''}"

    def scenario_long(self):
        return f"{self.scenario()} ({' + '.join(self.hosts)})"

    def config(self):
        return CONF_LABEL.get(self.mode, self.mode)

    def device(self, index):
        return next((d for d in self.devices if d["index"] == index), None)


def devices_text(run):
    """Devices of a run, as "RTX A2000 + Opteron 6272"; repeated names are counted ("2 x A100")."""
    names = [dev_short(d["name"]) for d in run.devices]
    return " + ".join(f"{names.count(n)} x {n}" if names.count(n) > 1 else n for n in dict.fromkeys(names))


def default_labels(runs):
    """One label per configuration: "<N> node(s): <balancing>", made longer only
    where two different configurations would share it."""
    def key(r):
        devs = tuple((d["type"], d["name"]) for d in r.devices)
        return r.r["application"].get("name"), tuple(r.hosts), devs, r.mode

    levels = [lambda r: f"{r.scenario()}: {r.config()}",
              lambda r: f"{r.scenario()} ({devices_text(r)}): {r.config()}",
              lambda r: f"{r.scenario_long()}, {devices_text(r)}: {r.config()}",
              lambda r: f"{r.r['application'].get('name')}, {r.scenario_long()}, {devices_text(r)}: {r.config()}"]
    owners = []
    for level in levels:
        seen = {}
        for r in runs:
            seen.setdefault(level(r), set()).add(key(r))
        owners.append(seen)
    labels = []
    for r in runs:
        k = key(r)
        labels.append(next((lv(r) for lv, seen in zip(levels, owners) if seen[lv(r)] == {k}), levels[-1](r)))
    return labels


def expand(paths):
    """Reports of each argument: the file itself, or the reports in a directory (natural order)."""
    def natural(name):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]

    out = []
    for path in paths:
        if os.path.isdir(path):
            files = []
            for name in sorted(os.listdir(path), key=natural):
                full = os.path.join(path, name)
                if name.endswith(".json") and os.path.isfile(full):
                    try:
                        with open(full) as f:
                            if json.load(f).get("format") == "harmony-execution-report":
                                files.append(full)
                    except (OSError, ValueError):
                        pass
            if not files:
                sys.exit(f"{path}: no HARMONY execution report in this directory")
            out.append(files)
        else:
            out.append([path])
    return out


def representative(runs):
    mean = statistics.mean(r.wall for r in runs)
    return min(runs, key=lambda r: abs(r.wall - mean))


def device_color(name, j):
    return DEV_COLOR.get(dev_short(name), DEV_PALETTE[j % len(DEV_PALETTE)])


def time_of(x):
    """The six parts of the time of a device entry (whole run or interval)."""
    if "time" in x:
        return {k: float(x["time"].get(k, 0.0)) for k, _, _ in TIME}
    a, i = x["activity"], x.get("idle_while")
    if i is None:
        sys.exit("execution report without the idle time of the devices: write it again with this version of HARMONY")
    g = lambda d, *keys: sum(float(d.get(k, 0.0)) for k in keys)
    return {"opencl_kernels_s": g(a, "kernel_s"),
            "opencl_copies_s": g(a, "halo_s", "migration_s", "gather_s", "other_copies_s"),
            "wait_opencl_s": g(i, "opencl_launch_s", "opencl_wait_s", "halo_s", "migration_s", "gather_s"),
            "wait_mpi_halo_s": g(i, "mpi_halo_s"),
            "wait_mpi_other_s": g(i, "mpi_migration_s", "mpi_balance_s", "mpi_barrier_s", "mpi_sync_s"),
            "wait_host_s": g(i, "balance_s", "statistics_s", "outside_harmony_s")}


def device_label(d):
    return (f"{dev_short(d['name'])} ({d['type'].upper()}, device {d['index']}, process {d['rank']}, "
            f"{HOST_SHORT(d.get('host'))})")


def devices_in_order(run):
    """Devices of every process: GPUs first, then accelerators and CPUs."""
    kind = {"gpu": 0, "accelerator": 1, "cpu": 2}
    return sorted(run.devices, key=lambda d: (d["rank"], kind.get(d["type"], 3), d["index"]))


# ---------------------------------------------------------------- critical path

def plot_critical(groups, title):
    bars, notes = [], []
    several = any(len(rs) > 1 for rs in groups.values())
    for label, rs in groups.items():
        rep = representative(rs)
        dev = rep.device(rep.r["critical_path"]["device"])
        if dev is None:
            continue
        bars.append((label, time_of(dev)))
        run = f", run {rep.number}" if len(rs) > 1 else ""
        notes.append(f"{fmt_s(rep.wall)} ({dev_short(dev['name'])}, {dev['type'].upper()}, "
                     f"device {dev['index']}, process {dev['rank']}{run})")
    if not bars:
        return True
    xmax = max(sum(v.values()) for _, v in bars) * 1.02
    head = f"{title}: critical path (time of the slowest device)" + \
        (" - run closest to the mean time" if several else "")
    notes_in = max(text_in(n, 8) for n in notes) + 0.15
    return figure("critical_path", head, [("", bars, notes)], 1, 12.0, 0.34, xmax, False,
                  xlabel="Time (s)", notes_in=notes_in)


# ---------------------------------------------------------------- devices

def plot_devices(groups, title):
    panels, xmax = [], 0.0
    several = any(len(rs) > 1 for rs in groups.values())
    for label, rs in groups.items():
        rep = representative(rs)
        bars = [(device_label(d), time_of(d)) for d in devices_in_order(rep)]
        xmax = max([xmax] + [sum(v.values()) for _, v in bars])
        run = f", run {rep.number}" if len(rs) > 1 else ""
        panels.append((f"{label} ({fmt_s(rep.wall)}{run})", bars, None))
    head = f"{title}: time of every device" + (" - run closest to the mean time" if several else "")
    return figure("devices", head, panels, 1, 12.0, 0.3, xmax * 1.02, False, xlabel="Time (s)")


# ---------------------------------------------------------------- intervals

def plot_intervals(run, title):
    ivs = [iv for iv in run.r["intervals"] if iv["last_iteration"] >= iv["first_iteration"] and iv["wall_s"] > 0]
    if not ivs:
        return True
    marks = {"warm-up probe": "◇", "balancing": "◆"}
    seen = set()

    def ilabel(iv):
        a, b = iv["first_iteration"] - 1, iv["last_iteration"]
        mark = marks.get(iv["trigger"])
        if mark:
            seen.add(iv["trigger"])
        per = 1000 * iv["wall_s"] / max(b - a, 1)
        return f"{a:,}–{b:,} ({per:.0f} ms/it)" + (f" {mark}" if mark else "")

    labels = [ilabel(iv) for iv in ivs]
    devs = devices_in_order(run)
    per_rank = [sum(1 for d in devs if d["rank"] == p["rank"]) for p in run.processes]
    cols = min(max(per_rank + [1]), 3)
    one_each = cols == 1  # one device per process: fill the rows
    panels = []
    for p in run.processes:
        for d in (d for d in devs if d["rank"] == p["rank"]):
            bars = []
            for lbl, iv in zip(labels, ivs):
                x = next((y for y in iv["devices"] if y["index"] == d["index"]), None)
                vals = time_of(x) if x else {}
                total = sum(vals.values()) or 1.0
                bars.append((lbl, {k: 100.0 * v / total for k, v in vals.items()}))
            panels.append((device_label(d), bars, None))
        while not one_each and len(panels) % cols:
            panels.append(None)
    if one_each:
        cols = min(3, len(panels))
    head = f"{title}, {run.scenario_long()}, {run.config()}: time of every device in each iteration interval (%)"
    notes = [text for trig, text in (("warm-up probe", "◇ ended by the warm-up probe"),
                                     ("balancing", "◆ ended by a balancing attempt")) if trig in seen]
    if notes:
        head += "\n" + "     ".join(notes)
    width = max(12.0, 5.6 * cols)
    return figure(f"intervals_{slug(run.label)}", head, panels, cols, width, 0.22, 100.0, True, label_size=8)


# ---------------------------------------------------------------- load balancing

def decisions_text(events):
    """Decisions of a run, worded as in the summary of the text report."""
    probe = next((e for e in events if e.get("warmup_probe")), None)
    attempts = [e for e in events if not e.get("warmup_probe")]
    applied = sum(1 for e in attempts if e["applied"])
    text = f"warm-up probe {'applied' if probe['applied'] else 'kept'}, " if probe else ""
    return text + f"{applied} of {len(attempts)} attempt{'s' if len(attempts) != 1 else ''} applied"


def decision_dash(event):
    """Dash type of a decision line: warm-up probe dashed, attempt solid (applied) or dotted (kept)."""
    if event.get("warmup_probe"):
        return 2
    return 1 if event["applied"] else 3


def plot_balancing(groups, title):
    confs = [(label, representative(rs)) for label, rs in groups.items()
             if representative(rs).r.get("balancing") or representative(rs).mode != "off"]
    if not confs:
        return True
    ncol = 1 if len(confs) == 1 else 2
    nrow = math.ceil(len(confs) / ncol)
    scen = sorted({rep.scenario_long() for _, rep in confs})
    several = any(len(rs) > 1 for rs in groups.values())
    head = (f"{title}, {' / '.join(scen)}: domain share of each device over the iterations"
            + (" (run closest to the mean time)" if several else ""))
    g = [f"set multiplot layout {nrow},{ncol} title {q(head)} font ',11'"]
    for k, (label, rep) in enumerate(confs):
        devs = rep.devices
        total = float(rep.r["run"].get("domain_elements") or sum(d["elements_start"] for d in devs) or 1)
        order = [d["index"] for d in devs]
        start = {p["device"]: p["elements"] for p in rep.r.get("partitions_start", [])} or \
            {d["index"]: d["elements_start"] for d in devs}
        events = rep.r.get("balancing", [])
        share = {i: 100.0 * start.get(i, 0) / total for i in order}
        steps = [(0, dict(share))]
        for ev in events:
            if ev["applied"] and ev.get("elements_after"):
                share = {i: 100.0 * e / total for i, e in zip(order, ev["elements_after"])}
                steps.append((ev["iteration"], share))
        steps.append((rep.iterations, steps[-1][1]))
        rows = []
        for j, (it, sh) in enumerate(steps):
            cum, row = 0.0, []
            for dv in order:
                row += [cum, cum + sh.get(dv, 0.0)]
                cum += sh.get(dv, 0.0)
            if j > 0:
                rows.append([it] + rows[-1][1:])
            rows.append([it] + row)
        p = datafile(f"bal_{k}.dat", rows)
        run = f"run {rep.number}, " if len(groups[label]) > 1 else ""
        ptitle = f"{label} ({run}{fmt_s(rep.wall)})\n{decisions_text(events)}"
        g.append(f"set title {q(ptitle)} font ',10'")
        g.append("set xlabel 'Iteration'\nset ylabel 'Domain share (%)'")
        g.append(f"set xrange [0:{max(rep.iterations, 1)}]\nset yrange [0:100]\nset grid lc rgb '#dddddd'")
        g.append("set style fill solid 0.9 noborder")
        g.append("unset arrow")
        for e in events:
            g.append(f"set arrow from {e['iteration']},0 to {e['iteration']},100 nohead front lw 0.8 "
                     f"lc rgb '#000000' dt {decision_dash(e)}")
        g.append("set key outside right top vertical samplen 1.5 font ',8'")
        parts = []
        names = [dev_short(d["name"]) for d in devs]
        for j, d in enumerate(devs):
            nm = names[j] if names.count(names[j]) == 1 else f"{names[j]} {d['index']}"
            dtitle = f"{nm} ({d['type'].upper()}, {HOST_SHORT(d.get('host'))})"
            parts.append(f"'{p}' using 1:{2 + 2 * j}:{3 + 2 * j} with filledcurves lc rgb '{device_color(d['name'], j)}' "
                         f"title {q(dtitle)}")
        if any(e.get("warmup_probe") for e in events):
            parts.append("NaN with lines lc rgb '#000000' dt 2 title 'Warm-up probe'")
        parts.append("NaN with lines lc rgb '#000000' dt 1 title 'Attempt: division applied'")
        parts.append("NaN with lines lc rgb '#000000' dt 3 title 'Attempt: division kept'")
        g.append("plot " + ", \\\n     ".join(parts))
    g.append("unset multiplot")
    return run_gnuplot("load_balancing", "\n".join(g) + "\n", 7 * ncol, 4 * nrow)


# ---------------------------------------------------------------- main

def main():
    global OUT, WORK, FORMATS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", nargs="+", help="execution reports (JSON), or directories with the reports "
                                              "of one configuration")
    ap.add_argument("-o", "--output", default="harmony_graphs", help="output directory")
    ap.add_argument("--title", help="title of the graphs (default: application name)")
    ap.add_argument("--label", action="append", default=[], help="configuration of each REPORT argument, in order")
    ap.add_argument("--format", default="pdf,png", help="pdf and/or png (default: pdf,png)")
    args = ap.parse_args()
    if args.label and len(args.label) != len(args.reports):
        sys.exit("give one --label per REPORT argument (file or directory), or none")

    OUT = args.output
    WORK = os.path.join(OUT, "_data")
    FORMATS = [f.strip() for f in args.format.split(",") if f.strip()]
    os.makedirs(WORK, exist_ok=True)

    runs, given = [], []
    for i, files in enumerate(expand(args.reports)):
        for path in files:
            runs.append(Run(path))
            given.append(args.label[i] if args.label else None)
    labels = given if args.label else default_labels(runs)
    groups = {}
    for run, label in zip(runs, labels):
        run.label = label
        groups.setdefault(label, []).append(run)
        found = re.search(r"run[_-]?(\d+)", os.path.basename(run.path))
        run.number = int(found.group(1)) if found else len(groups[label])
    if not args.label:  # default labels: by number of nodes, then no balancing, static, dynamic
        order = list(CONF_LABEL)
        groups = dict(sorted(groups.items(), key=lambda g: (len(g[1][0].hosts), order.index(g[1][0].mode)
                                                            if g[1][0].mode in order else len(order), g[0])))
    title = args.title or " / ".join(dict.fromkeys(r.r["application"].get("name") or "HARMONY" for r in runs))

    ok = plot_critical(groups, title)
    ok = plot_devices(groups, title) and ok
    for label, rs in groups.items():
        ok = plot_intervals(representative(rs), title) and ok
    ok = plot_balancing(groups, title) and ok
    print(os.path.abspath(OUT))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
