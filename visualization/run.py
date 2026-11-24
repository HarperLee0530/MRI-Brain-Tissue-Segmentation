"""Render the static IBSR figure suite from a release checkout."""
import argparse
from pathlib import Path
import subprocess
import sys

# VS Code's Run Python File starts with visualization/ on the import path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
from threadpoolctl import threadpool_limits

from visualization import brain, statistics, surface
from visualization.prediction_provider import NAMES, Provider
from v3.run import ROOT, configure_data, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit","aggregate","qualitative","reconstruction","full"),
                        default="qualitative")
    parent_data = ROOT.parent / "data"
    use_parent = ((parent_data / "metadata/alignment_verified.json").is_file()
                  and (parent_data / "raw/20Normals_T1_analyze").is_dir())
    parser.add_argument("--data-root", type=Path, default=ROOT.parent if use_parent else ROOT)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--subject")
    parser.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--theme", choices=("paper","presentation","both"), default="both")
    parser.add_argument("--output", type=Path, help="Override aggregate or protected local output")
    args = parser.parse_args()
    themes = ["paper","presentation"] if args.theme == "both" else [args.theme]
    local = ROOT / "figures/local_qualitative/visualization_v1"
    public = ROOT / "visualization/figures"
    if args.output:
        if args.mode == "aggregate":
            public = args.output.resolve()
        else:
            local = args.output.resolve()
            if local.is_relative_to(ROOT):
                relative = local.relative_to(ROOT).as_posix() + "/"
                ignored = subprocess.run(["git","check-ignore","-q",relative],cwd=ROOT).returncode == 0
                if not ignored:
                    parser.error("MRI outputs inside the checkout must be in an ignored directory.")
    if args.mode in ("aggregate","full"):
        for theme in themes:
            statistics.render(public,theme)
        if args.mode == "aggregate":
            return
    configure_data(args.data_root.resolve())
    provider = Provider((args.artifact_root or args.data_root).resolve(),local/"predictions")
    clean = provider.table[provider.table.noise.eq(0)].pivot(index="subject",columns="group",values="macro_f1")
    deltas = clean.G3-clean.G0
    sid = args.subject or (clean.G3-clean.G3.median()).abs().idxmin()
    if sid not in clean.index:
        parser.error(f"Unknown held-out subject: {sid}")
    subjects = list(dict.fromkeys([sid,deltas.idxmax(),deltas.idxmin(),"4_8","8_4"]))
    cases = [(sid,0.)] if args.mode == "reconstruction" else ([(s,0.) for s in subjects]+[(sid,.03),(sid,.05)])
    with threadpool_limits(limits=1):
        if args.mode != "audit":
            provider.prepare(cases)
        for case,dose in cases:
            provider.fetch(case,dose,args.models)
        manifest = "predictions_reconstruction.json" if args.mode == "reconstruction" else "predictions.json"
        write(local/"manifests"/manifest,dict(default_subject=sid, subjects=subjects,
              planned_case_noise_pairs=cases, records=[dict(subject=s,noise=d,**e)
                  for (s,d,n),e in provider.evidence.items()]))
        if args.mode in ("qualitative","full"):
            for theme in themes:
                brain.render(provider,local,sid,subjects,theme,args.models)
        if args.mode in ("reconstruction","full"):
            for theme in themes:
                surface.render(provider,local,sid,theme)


if __name__ == "__main__":
    main()
