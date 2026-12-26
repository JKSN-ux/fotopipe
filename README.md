# fotopipe

Brings a folder of photos to one consistent look, even when every shot has a
different exposure, black point and white balance.

A LUT alone cannot do that. It is a fixed transform, so on a photo that is
already warmer or darker it amplifies the difference. fotopipe therefore works
in stages:

1. **Normalise**: black point, white point, midtone and white balance are
   measured per image and corrected.
2. **Look**: one 3D LUT, identical for every image.
3. **Local corrections** (macOS only): lifts a subject that is too dark and
   pulls down a sky that is too bright, using masks from Apple's Vision
   framework.

## Install

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and `ffmpeg`. `exiftool`
is needed to keep EXIF data, ImageMagick (`magick`) only for `look --hald`.

```bash
git clone https://github.com/JKSN-ux/fotopipe.git
cd fotopipe
uv sync
```

## Use

```bash
# grade a folder (JPEG, PNG, TIFF, WebP and common RAW formats)
uv run fotopipe batch ~/Pictures/shoot --look film.cube

# normalise only
uv run fotopipe batch ~/Pictures/shoot

# dial the correction down (0 = off, 1 = full)
uv run fotopipe batch ~/Pictures/shoot --exposure 0.5 --wb 0.7
```

Results go to `<folder>/graded/`, with a `report.json` holding the measurements
for each image. Originals are not changed.

### Build a look

```bash
# from a colour cube you grade in any editor
uv run fotopipe look --hald
uv run fotopipe look --from-hald hald_graded.png -o film.cube

# from one before/after pair; colours missing from the photo are interpolated
uv run fotopipe look --from-pair before.jpg after.jpg -o film.cube
```

## Status

Early version, built with Claude Code. Command-line messages are currently in
German. There is no automated test suite yet.

## License

MIT
