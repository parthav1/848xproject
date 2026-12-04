"""Assemble a trace frame directory (NN.jpg files written by dyn/trace.py) into an mp4.
Login-node safe: no simulator, no GPU -- only reads jpgs and writes a video. Usage:
    python scripts/render_trace_video.py <trace_frame_dir> <out.mp4> [fps]
"""
import sys
from pathlib import Path
import imageio.v2 as imageio

src = Path(sys.argv[1])
out = Path(sys.argv[2])
fps = int(sys.argv[3]) if len(sys.argv) > 3 else 20
frames = sorted(src.glob('*.jpg'))
if not frames:
    print(f'no jpg frames in {src}')
    sys.exit(1)
out.parent.mkdir(parents=True, exist_ok=True)
try:
    w = imageio.get_writer(out, fps=fps, macro_block_size=None)
    for f in frames:
        w.append_data(imageio.imread(f))
    w.close()
    print(f'wrote {out} ({len(frames)} frames @ {fps} fps)')
except Exception as e:  # ffmpeg backend missing -> fall back to an animated GIF
    gif = out.with_suffix('.gif')
    imageio.mimsave(gif, [imageio.imread(f) for f in frames], duration=1.0 / fps)
    print(f'mp4 backend unavailable ({e!r}); wrote {gif} instead ({len(frames)} frames)')
