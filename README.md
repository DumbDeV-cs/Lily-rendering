# Lily-rendering

A procedural Python animation of a red spider lily, composed as a vertical 9:16 reel.

## Render

Requires Python 3.10+, Pillow, NumPy, and FFmpeg available on `PATH`.

```powershell
python spider_lily_reel.py
```

The script writes an 8-second 720 × 1280 MP4 beside itself. Change the length or output path with `--seconds` and `--output`.

## Included files

- `spider_lily_reel.py` — renderer source
- `spider_lily_reel.mp4` — rendered sample
- `preview.jpg` — still from the finished reel
