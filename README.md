# Motionplate

Read a short video interval as a sequence of annotated still images. The CLI and
local MCP server use the same CPU renderer. No inference service is required.

## Try it

With [uv](https://docs.astral.sh/uv/), run directly from GitHub:

```sh
uvx --from git+https://github.com/rndmcnlly/motionplate motionplate demo
```

Open `demo/orientation.png` once, then `demo/observation-000.png`. Which way
does the disk travel? Check against `demo/disk.mp4` or run again with `--measure`.
The demo generates everything locally.

From a checkout:

```sh
uv run motionplate demo
```

## Read a local file

```sh
uv run motionplate orient
uv run motionplate inspect clip.mp4
uv run motionplate read clip.mp4 --start 2 --end 4 -n 4
uv run motionplate read clip.mp4 --start 3 --end 3.5 --view frames -n 3 -o detail
```

Each observation is a PNG and JSON sidecar in `observations/` by default.
The CLI prints one JSON record per image. Reusing a directory replaces matching
filenames. `--crop X Y WIDTH HEIGHT` selects a rectangle in decoded pixels
before resizing. Coordinates start at the top left, before display rotation.

`-n` sets a budget of 1–32 equal time bins. Times are seconds from video start,
including `start` and excluding `end`. The default is half a second per bin.
Only frames whose presentation starts in a bin count. Empty bins are skipped;
one sample yields a still. Motion plates keep up to 12 samples per bin.
`--view frames` picks the frame nearest each bin's midpoint. For fast events,
shorten the interval or increase the budget. Audio is ignored.

### Reading a plate

* **Main image:** a middle sample, sharpened with motion-aligned neighbors.
* **Bottom:** follow horizontal position as time runs down. **Right:** follow
  vertical position as time runs right. Numbers index the `timestamps` array
  starting at 1. Tick spacing is uniform even when actual time gaps vary.
  Between ticks, optical flow estimates intermediate views.
* **Lower right:** motion relative to estimated background drift. Match hues to
  the compass rim. White bars summarize common directions. The central arrow
  shows background image drift, a dot means little drift, and `?` means a weak
  fit, with motion shown in screen coordinates.
* **Gold rules:** possible cuts. The main image and motion inset use only the
  segment containing the anchor. Confirm surprising events with `--view frames`.

`--measure` adds a rough signed change estimate in the 864×486 letterboxed
anchor's pixels, positive right and down. Use it for one isolated mover against
a still background. Weak axes default to zero. It requires at least four
samples and no detected cut. See the [research note](RESEARCH.md).

## Local MCP

Launch a stdio server with `uv --directory /absolute/path/to/motionplate run motionplate mcp`.
For clients accepting `mcpServers`, use GitHub directly:

```json
{
  "mcpServers": {
    "motionplate": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/rndmcnlly/motionplate", "motionplate", "mcp"]
    }
  }
}
```

Use an image-capable client. Call `motionplate_orient` once per context,
`motionplate_inspect` for duration and dimensions, then `motionplate_read`
with an absolute `path`, `start`, `end` and `observations`. Each observation
arrives as JSON text followed by a PNG image block. For a first look, describe
what happens before requesting a measurement. Inspect a shorter interval or
crop to check a hypothesis.

## Python

```python
from motionplate import inspect, orient, read

card = orient()
print(card.metadata["legend"], inspect("clip.mp4"))
for obs in read("clip.mp4", start=0, end=1, observations=2):
    print(obs.metadata["timestamps"], len(obs.png))
```
