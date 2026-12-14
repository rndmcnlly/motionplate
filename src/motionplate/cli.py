"""Command line and local stdio adapters."""

import argparse
import json
from pathlib import Path

import av
import cv2 as cv

from . import View, example, inspect, orient, read


def serve():
    from mcp.server.fastmcp import FastMCP, Image

    server = FastMCP("motionplate")

    def content(observation):
        return [json.dumps(observation.metadata), Image(data=observation.png, format="png")]

    @server.tool()
    def motionplate_orient(measure: bool = False):
        """Get a legend and worked examples once per context, before reading motion plates."""
        return content(orient(measure))

    @server.tool()
    def motionplate_inspect(path: str):
        """Inspect a local video by absolute path. Duration in seconds, dimensions in pixels."""
        return inspect(path)

    @server.tool()
    def motionplate_read(
        path: str,
        start: float = 0,
        end: float | None = None,
        observations: int = 1,
        view: View = "motion",
        crop: tuple[int, int, int, int] | None = None,
        measure: bool = False,
    ):
        """Read local video [start,end) in seconds. Default 0.5 s per observation.
        Use motionplate_orient once. Each nonempty bin returns timestamps and a PNG.
        Choose frames for ordinary stills. Crop: [x,y,width,height] in source pixels.
        Measure estimates change for one isolated mover only. No audio.
        """
        return [
            part
            for obs in read(path, start, end, observations, view, crop, measure)
            for part in content(obs)
        ]

    server.run(transport="stdio")


def demo(path):
    with av.open(str(path), "w") as v:
        stream = v.add_stream("mpeg4", rate=24)
        stream.width, stream.height = 864, 486
        stream.pix_fmt = "yuv420p"
        for image in example(1, -1):
            v.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
        v.mux(stream.encode())


def main():
    parser = argparse.ArgumentParser(prog="motionplate")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("mcp", help="serve tools over stdio")
    commands.add_parser("inspect", help="print video metadata").add_argument("path")

    def output_command(command, help_text):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument(
            "-o",
            "--output",
            type=Path,
            default=Path("demo" if command == "demo" else "observations"),
            help="output directory",
        )
        sub.add_argument(
            "--measure", action="store_true", help="estimate change for a single isolated mover"
        )
        return sub

    output_command("orient", "save worked examples")
    output_command("demo", "generate and read a moving disk")
    sub = output_command("read", "save observations from a local video")
    sub.add_argument("path")
    sub.add_argument("--start", type=float, default=0, help="seconds from video start")
    sub.add_argument(
        "--end", type=float, help="exclusive end in seconds (default: 0.5 s per observation)"
    )
    sub.add_argument(
        "-n", "--observations", type=int, default=1, help="number of equal time bins (1–32)"
    )
    sub.add_argument("--view", choices=["motion", "frames"], default="motion")
    sub.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    args = parser.parse_args()
    try:
        if args.command == "mcp":
            return serve()
        if args.command == "inspect":
            print(json.dumps(inspect(args.path)))
            return
        args.output.mkdir(parents=True, exist_ok=True)

        def save(name, obs):
            path = args.output / f"{name}.png"
            path.write_bytes(obs.png)
            path.with_suffix(".json").write_text(json.dumps(obs.metadata, indent=2) + "\n")
            print(json.dumps(dict(image=str(path), **obs.metadata)))

        if args.command in ("orient", "demo"):
            save("orientation", orient(args.measure))
            if args.command == "orient":
                return
            path = args.output / "disk.mp4"
            demo(path)
            items = read(path, measure=args.measure)
        else:
            items = read(
                args.path,
                args.start,
                args.end,
                args.observations,
                args.view,
                args.crop,
                args.measure,
            )
        for obs in items:
            save(f"observation-{obs.metadata['index']:03d}", obs)
    except (OSError, ValueError, av.FFmpegError, cv.error, OverflowError) as exc:
        parser.error(str(exc))
