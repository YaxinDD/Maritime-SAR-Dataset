"""Compute run-level and five-run statistics using the revised manuscript."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

ALGORITHMS = ("KSAGA", "SAGA", "KGA", "NSGA-II", "MOPSO")
RUNS = range(1, 6)
CASES = [(r, b, d, f"R{r}x{r}_B{b}_DEN{d}.xlsx")
         for (r, b), d in product(((20, 2), (10, 4), (5, 8)), (1, 2, 3))]
SHEET = "Pareto solutions"
OUTPUT = "HV_SP_QM_9cases_results.xlsx"
SOURCE = ("AOR first-revision revised_manuscript_unmarked.tex, "
          "algorithm comparison, lines 1499 and 1580–1588")


def read_case(path, case):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if workbook.sheetnames != [SHEET]:
            raise ValueError(f"{path.name}: expected exactly one sheet named {SHEET!r}")
        groups = defaultdict(list)
        headers = None
        for row_number, row in enumerate(workbook[SHEET].values, 1):
            if all(value is None for value in row):
                continue
            if headers is None:
                headers = [str(value).strip() for value in row]
                run_name = "Run (Figure)" if "Run (Figure)" in headers else "Run"
                fields = ("Instance", "Algorithm", run_name, "Pareto point", "Response time", "Total Cost")
                indices = [headers.index(name) for name in fields]
                continue
            instance, algorithm, run, point, time, cost = (row[i] for i in indices)
            location = f"{path.name}/{SHEET}!{row_number}"
            match = re.fullmatch(r"R\s*=\s*(\d+)\s*[×xX]\s*(\d+)\s*;\s*B\s*=\s*(\d+)\s*;\s*DEN\.?\s*=\s*(\d+)", str(instance).strip())
            if not match or tuple(map(int, match.groups())) != (case[0], *case):
                raise ValueError(f"{location}: inconsistent Instance {instance!r}")
            if algorithm not in ALGORITHMS or type(run) is not int or run not in RUNS:
                raise ValueError(f"{location}: unexpected group {(algorithm, run)!r}")
            if type(point) is not int or point <= 0:
                raise ValueError(f"{location}: invalid Pareto point label {point!r}")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in (time, cost)):
                raise ValueError(f"{location}: objectives must be finite Excel numbers")
            groups[algorithm, run].append((float(time), float(cost), row_number))
    finally:
        workbook.close()
    missing = set(product(ALGORITHMS, RUNS)) - groups.keys()
    if missing:
        raise ValueError(f"{path.name}: missing groups {sorted(missing)}")
    return groups


def front(records):
    """Keep the earliest exact objective pair; sort and sweep a minimization front."""
    seen, duplicates = {}, []
    for time, cost, row in records:
        if (time, cost) in seen:
            duplicates.append(row)
        else:
            seen[time, cost] = row
    best_cost = math.inf
    kept, dominated = [], []
    for (time, cost), row in sorted(seen.items()):
        if cost < best_cost:
            kept.append((time, cost))
            best_cost = cost
        else:
            dominated.append(row)
    return np.asarray(kept, dtype=np.float64), duplicates, dominated


def metrics(points, ref):
    if len(points) < 2:
        raise ValueError("SP requires at least two distinct non-dominated points")
    if np.any(points >= ref):
        raise ValueError("HV reference must be strictly worse in both objectives")
    # The front is sorted by increasing F1 and decreasing F2. Each vertical strip
    # has disjoint F1 extent, so its area is counted exactly once.
    widths = np.diff(np.r_[points[:, 0], ref[0]])
    hv = math.fsum(widths * (ref[1] - points[:, 1]))
    delta = points[:, None, :] - points[None, :, :]
    distances = np.hypot(delta[..., 0], delta[..., 1])
    np.fill_diagonal(distances, np.inf)
    sp = float(np.std(distances.min(axis=1), ddof=1))
    return hv, sp, len(points)


def compute(directory):
    missing = [name for _, _, _, name in CASES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing specified workbooks: " + ", ".join(missing))
    settings = [
        ("Source", SOURCE),
        ("Objectives", "F1 = Response time, F2 = Total Cost. Both minimized; stored numeric values read directly."),
        ("HV", "Exact union of rectangles from each run front to its case reference, by disjoint vertical strips."),
        ("Reference", "1.1 times each objective maximum across the 25 individual non-dominated fronts in the case."),
        ("Normalization", "None for HV or SP. Normalization bounds are not applicable."),
        ("SP", "Sample SD (N-1) of each point's nearest other point's Euclidean distance in raw objective space."),
        ("QM", "Number of distinct non-dominated objective pairs within the run. No pooled reference front."),
        ("Duplicates and dominance", "Exact duplicate objective pairs retain earliest Excel row. Remove within-run points weakly worse in both objectives and strictly worse in at least one."),
        ("Run statistics", "Mean and sample SD (ddof=1) over exactly five independent runs per case and algorithm."),
        ("Software", f"Python {platform.python_version()}; NumPy {np.__version__}; openpyxl {openpyxl.__version__}"),
    ]
    references, audit, summaries, runs = [], [], [], []
    for r, b, den, name in CASES:
        groups = read_case(directory / name, (r, b, den))
        fronts = {key: front(values) for key, values in groups.items()}
        worst = np.concatenate([value[0] for value in fronts.values()]).max(axis=0)
        ref = worst * 1.1
        case = (f"{r}×{r}", b, den)
        references.append((*case, name, *worst.tolist(), *ref.tolist()))
        print(f"{name}: {len(groups)} runs; {sum(map(len, groups.values()))} input points; "
              f"{sum(len(item[1]) for item in fronts.values())} duplicates; "
              f"{sum(len(item[2]) for item in fronts.values())} dominated; ref={tuple(ref)}")
        for algorithm in ALGORITHMS:
            values = []
            for run in RUNS:
                points, duplicates, dominated = fronts[algorithm, run]
                try:
                    hv, sp, qm = metrics(points, ref)
                except ValueError as error:
                    raise ValueError(f"{name}, {algorithm}, run {run}: {error}") from error
                runs.append((*case, algorithm, run, qm, hv, sp, qm))
                values.append((hv, sp, qm))
                audit.append((*case, algorithm, run, len(groups[algorithm, run]), len(duplicates),
                              len(dominated), qm, ", ".join(map(str, duplicates)),
                              ", ".join(map(str, dominated))))
            statistics = tuple(number for column in np.asarray(values).T
                               for number in (float(column.mean()), float(column.std(ddof=1))))
            summaries.append((*case, algorithm, *statistics))
            print(f"  {algorithm:8} " + "  ".join(f"{m} {statistics[i]:.6f} ± {statistics[i+1]:.6f}"
                                                    for m, i in zip(("HV", "SP", "QM"), (0, 2, 4))))
    return summaries, runs, settings, references, audit


def export(path, summaries, runs, settings, references, audit):
    book = openpyxl.Workbook()
    summary = book.active
    summary.title = "Summary"
    detail = book.create_sheet("Run-level results")
    config = book.create_sheet("Metric settings")
    key = ("R", "B", "DEN.", "Algorithm")
    summary.append((*key, "HV Mean", "HV SD", "SP Mean", "SP SD", "QM Mean", "QM SD"))
    detail.append((*key, "Run", "Pareto points", "HV", "SP", "QM"))
    for sheet, rows, size, first_metric in [(summary, summaries, 5, 5), (detail, runs, 25, 7)]:
        for row in rows:
            sheet.append(row)
        sheet.freeze_panes = "E2"
        sheet.auto_filter.ref = sheet.dimensions
        for i, row in enumerate(sheet.iter_rows(min_row=2)):
            for cell in row:
                if (i // size) % 2:
                    cell.fill = PatternFill("solid", fgColor="E8F0F5")
                if cell.column >= first_metric:
                    cell.number_format = "#,##0.000000"
    config.append(("Setting", "Value"))
    for row in settings:
        config.append(row)
    config.append(())
    ref_header = config.max_row + 1
    config.append(("R", "B", "DEN.", "Workbook", "Worst F1", "Worst F2", "Reference F1", "Reference F2"))
    for row in references:
        config.append(row)
    config.append(())
    audit_header = config.max_row + 1
    config.append((*key, "Run", "Input points", "Duplicates removed", "Dominated removed",
                   "Points retained", "Duplicate Excel rows", "Dominated Excel rows"))
    for row in audit:
        config.append(row)
    for sheet, headers in [(summary, (1,)), (detail, (1,)), (config, (1, ref_header, audit_header))]:
        for index in headers:
            for cell in sheet[index]:
                if cell.value is not None:
                    cell.fill = PatternFill("solid", fgColor="263C4C")
                    cell.font = Font(color="FFFFFF", bold=True)
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = min(
                75, max(12, max(len(str(cell.value or "")) for cell in column) + 2)
            )
    for row in config.iter_rows(min_row=2, max_row=1+len(settings)):
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        config.row_dimensions[row[1].row].height = 44
    book.save(path)


def verify(path):
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        assert book.sheetnames == ["Summary", "Run-level results", "Metric settings"]
        groups = defaultdict(dict)
        for *key, run, count, hv, sp, qm in list(book["Run-level results"].values)[1:]:
            assert run not in groups[tuple(key)] and count == qm and count >= 2
            assert all(type(value) in (int, float) and math.isfinite(value) for value in (hv, sp, qm))
            groups[tuple(key)][run] = (hv, sp, qm)
        rows = list(book["Summary"].values)[1:]
        assert len(rows) == len(groups) == 45
        for row in rows:
            values = groups.pop(tuple(row[:4]))
            assert sorted(values) == list(RUNS)
            recomputed = tuple(number for col in np.asarray(list(values.values())).T
                               for number in (col.mean(), col.std(ddof=1)))
            np.testing.assert_allclose(row[4:], recomputed, rtol=5e-14, atol=1e-12)
        assert not groups
    finally:
        book.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.input_dir / OUTPUT
    if output.suffix.lower() != ".xlsx" or any(
        output.resolve() == (args.input_dir / name).resolve() for _, _, _, name in CASES
    ):
        parser.error("Output must be an .xlsx path distinct from all nine input files.")
    results = compute(args.input_dir)
    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / output.name
        export(candidate, *results)
        verify(candidate)
        candidate.replace(output)
    print(f"Verified: 225 runs, 45 summaries. Saved {output}")


if __name__ == "__main__":
    main()

