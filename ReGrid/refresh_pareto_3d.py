"""Refresh only saved 3D Pareto images, without rerunning candidate analyses."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np

from pareto_plot_style import save_pareto_figure
from saved_pareto_loader import load_saved_pareto_front
from reuse_genetic_opt import objective_coordinate_matrix


IMAGE_NAMES = ("reuse_genetic_pareto_front.png", "reuse_genetic_pareto_only.png")


def refresh(directory, filenames=None):
    directory = Path(directory)
    written = []
    for filename, only_front in (("reuse_genetic_pareto_front.png",False),
                                 ("reuse_genetic_pareto_only.png",True)):
        target = directory/filename
        if filenames is not None and filename not in filenames:
            continue
        if not target.exists():
            continue
        source = directory/"reuse_genetic_pareto_front.json"
        global_source = directory/"reuse_genetic_pareto_front_global.json"
        if only_front and global_source.exists():
            source = global_source
        front,all_evaluations,names = load_saved_pareto_front(str(directory),pareto_json_path=str(source))
        if len(names) != 3:
            continue
        coords = objective_coordinate_matrix(front,names)
        fig = Figure()
        ax = fig.add_subplot(111,projection="3d")
        clouds = [coords]
        if not only_front:
            feasible = objective_coordinate_matrix([e for e in all_evaluations if e.feasible],names)
            feasible = feasible[np.isfinite(feasible).all(axis=1)]
            if len(feasible):
                ax.scatter(*feasible.T)
                clouds.append(feasible)
        ax.scatter(*coords.T)
        ax.set(xlabel=names[0],ylabel=names[1],zlabel=names[2])
        points = np.vstack(clouds)
        points = points[np.isfinite(points).all(axis=1)]
        descriptor,temporary = tempfile.mkstemp(prefix=target.stem+"_",suffix=".png",dir=directory)
        os.close(descriptor)
        try:
            save_pareto_figure(fig,temporary,is_3d=True)
            limits = [ax.get_xlim3d(),ax.get_ylim3d(),ax.get_zlim3d()]
            assert all(lo < points[:,i].min() <= points[:,i].max() < hi
                       for i,(lo,hi) in enumerate(limits))
            # Replace the PNG only after rendering has finished.
            os.replace(temporary,target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        written.append(dict(path=str(target),pareto_points=len(coords),limits=limits))
    return written


def image_signatures(directory):
    signatures = {}
    for name in IMAGE_NAMES:
        path = Path(directory)/name
        try:
            info = path.stat()
            signatures[name] = (info.st_mtime_ns,info.st_size)
        except FileNotFoundError:
            pass
    return signatures


def process_alive(pid):
    if os.name == "nt":
        # os.kill(pid, 0) is not a safe Windows liveness probe.
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE,wintypes.DWORD)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000,False,int(pid))
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle,0) == 0x00000102
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid),0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def watch(directory, pid, *, interval=3.0, status_path=None):
    """Repair PNGs overwritten by a run that imported the former plot code."""
    directory = Path(directory)
    rendered = {}
    observed = {}
    stable_since = time.monotonic()
    corrected = 0

    def status(state, **extra):
        payload = dict(state=state,watcher_pid=os.getpid(),analysis_pid=int(pid),
                       directory=str(directory.resolve()),corrected_images=corrected,
                       updated_at_unix=time.time(),**extra)
        if status_path:
            Path(status_path).write_text(json.dumps(payload,indent=2),encoding="utf-8")

    status("watching")
    while True:
        alive = process_alive(pid)
        current = image_signatures(directory)
        if current != observed:
            observed = current
            stable_since = time.monotonic()
        changed = [name for name,signature in current.items() if rendered.get(name) != signature]
        # A stable image avoids opening a file while the old process is writing it.
        if changed and time.monotonic()-stable_since >= interval:
            try:
                written = refresh(directory,changed)
                corrected += len(written)
                for name in changed:
                    signature = image_signatures(directory).get(name)
                    if signature is not None:
                        rendered[name] = signature
                observed = image_signatures(directory)
                status("watching" if alive else "completed",last_written=written)
                print(json.dumps(dict(corrected_images=corrected,files=[r["path"] for r in written])),flush=True)
            except (OSError,ValueError,KeyError,TypeError,AssertionError) as exc:
                status("retrying",error=str(exc))
                print(f"Retrying PNG refresh: {exc}",flush=True)
        if not alive and not changed:
            status("completed")
            break
        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories",nargs="+",type=Path)
    parser.add_argument("--watch-pid",type=int,help="Keep refreshing images until this analysis process exits.")
    parser.add_argument("--status-path",type=Path)
    args = parser.parse_args()
    if args.watch_pid is not None:
        if len(args.directories) != 1:
            parser.error("--watch-pid requires exactly one output directory")
        watch(args.directories[0],args.watch_pid,status_path=args.status_path)
    else:
        print(json.dumps([item for directory in args.directories for item in refresh(directory)],indent=2))
