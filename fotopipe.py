#!/usr/bin/env python3
"""fotopipe — bring a folder of photos to one look.

Two stages, deliberately separated:

  1. normalise  per image, measured   — kills the differences between shots
  2. look       identical for all     — a 3D LUT, so it cannot drift

A LUT can only hold colour. Anything spatial (light shaping, dodge/burn,
vignette) is by definition not a look and does not belong here.

Both stages run in ONE ffmpeg pass per image: measured at 157 ms/image on an
M1 Max, 8 parallel, EXIF preserved.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import local_stage as ls

Image.MAX_IMAGE_PIXELS = None

JPEG = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
RAW = {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf", ".rw2", ".pef"}
LUM = np.float32([0.2126, 0.7152, 0.0722])
PROXY = 512  # statistics do not need full resolution; 20x cheaper, same numbers


# --------------------------------------------------------------------------
# measure


@dataclass
class Stats:
    p1: float
    p50: float
    p99: float
    r: float
    g: float
    b: float
    clipped_hi: float  # % of pixels at the very top — cannot be recovered
    clipped_lo: float
    # Measured on near-neutral pixels ONLY. Comparing whole-image channel means
    # would flag a field of poppies as a colour cast, which it is not.
    cast: float


def load_proxy(path: Path, size: int = PROXY) -> np.ndarray:
    """Small RGB array for statistics. Orientation is irrelevant to a histogram."""
    if path.suffix.lower() in RAW:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(output_bps=8, use_camera_wb=True,
                                  half_size=True, no_auto_bright=True)
        im = Image.fromarray(rgb)
    else:
        im = Image.open(path)
        im.draft("RGB", (size * 2, size * 2))  # let the JPEG decoder skip data
        im = im.convert("RGB")
    im.thumbnail((size, size), Image.BILINEAR)
    return np.asarray(im.convert("RGB"), np.float32)


def measure(path: Path) -> Stats:
    a = load_proxy(path)
    lum = a @ LUM
    near_grey = (a.max(2) - a.min(2)) < 25
    if near_grey.sum() > 500:
        px = a[near_grey]
        cast = float(np.abs(px - px.mean(1, keepdims=True)).mean())
    else:
        cast = 0.0  # nothing neutral in frame — no basis to judge a cast
    return Stats(
        p1=float(np.percentile(lum, 1)),
        p50=float(np.percentile(lum, 50)),
        p99=float(np.percentile(lum, 99)),
        r=float(a[..., 0].mean()), g=float(a[..., 1].mean()),
        b=float(a[..., 2].mean()),
        clipped_hi=float((lum > 252).mean() * 100),
        clipped_lo=float((lum < 3).mean() * 100),
        cast=cast,
    )


# --------------------------------------------------------------------------
# normalise + look -> one ffmpeg filter chain


@dataclass
class Target:
    """Where every image should land before the look is applied."""
    p1: float = 10.0
    p50: float = 112.0
    p99: float = 245.0
    wb: float = 1.0        # 0 = leave white balance alone, 1 = fully neutral
    # Exposure is pulled TOWARD the target, not forced onto it: a high-key beach
    # shot is meant to be bright. 1.0 flattens every image to the same median and
    # looks wrong; 0 disables. Default from a 50-image validation set.
    exposure: float = 0.75
    max_gain: float = 1.25  # cap per-channel correction; beyond this it is a
                            # colour cast the photographer wanted, not an error
    max_gamma: tuple[float, float] = (0.45, 1.9)


def filter_chain(st: Stats, tgt: Target, lut: Path | None) -> str:
    # Order: white balance FIRST, then gamma, black/white point LAST. Gamma before
    # the levels, because the other way round the gamma lifts the blacks it was
    # just given and everything turns milky — clearly visible on flat RAW
    # renderings. And nothing may brighten AFTER the white point, or the headroom
    # it just protected is spent again.

    # white balance: pull channel means toward green, damped by tgt.wb
    def gain(mean: float) -> float:
        raw = st.g / max(mean, 1.0)
        return float(np.clip(1.0 + (raw - 1.0) * tgt.wb,
                             1 / tgt.max_gain, tgt.max_gain))

    # A white balance is a RATIO between channels, so it can be reached by pulling
    # the others down instead of pushing one up. Normalising to the largest gain
    # keeps the correction identical and never multiplies a channel through the
    # ceiling — a cool sky used to lose 18.7 % of the frame that way.
    g_r, g_b = gain(st.r), gain(st.b)
    norm = max(g_r, g_b, 1.0)
    g_r, g_g, g_b = g_r / norm, 1.0 / norm, g_b / norm
    # It darkens the frame though, so the tone solve below has to see the BALANCED
    # image — otherwise gamma aims at a midtone that no longer exists.
    wb_lum = float(g_r * LUM[0] + g_g * LUM[1] + g_b * LUM[2])

    mid = float(np.clip(st.p50 * wb_lum / 255, 0.02, 0.98))
    full = float(np.clip(tgt.p50 / 255, 0.02, 0.98))
    # damped in log space, which is where gamma lives
    want = float(np.clip(
        np.exp((1 - tgt.exposure) * np.log(mid) + tgt.exposure * np.log(full)),
        0.02, 0.98))
    # ffmpeg's eq applies out = in^(1/gamma) — verified empirically, gamma>1
    # brightens (the RECIPROCAL of the ImageMagick-style exponent). The closed
    # form for gamma alone lands short, because the levels that follow shift the
    # midtone again. So solve against the FULL chain: bisection over a monotone
    # 1-D function, ~30 evaluations, free at this scale.
    lo_p1 = float(np.clip(st.p1 * wb_lum / 255, 0, 1))
    lo_p99 = float(np.clip(st.p99 * wb_lum / 255, 0, 1))
    # p99 lands on tgt.p99, not on pure white. Driving it to 255 clipped the
    # brightest percent of EVERY image by construction; over a bright sky the
    # whole gradient died. The output white point is what expresses that — the
    # INPUT white point cannot, it can only stretch harder or less hard.
    omax = float(np.clip(tgt.p99 / 255, 0.5, 1.0))

    def after(g: float) -> tuple[float, float, float]:
        imin = float(np.clip(lo_p1 ** (1 / g) - tgt.p1 / 255, 0.0, 0.25))
        imax = float(np.clip(lo_p99 ** (1 / g), 0.45, 1.0))
        out = (mid ** (1 / g) - imin) / max(imax - imin, 1e-6) * omax
        return float(np.clip(out, 0, 1)), imin, imax

    g_lo, g_hi = tgt.max_gamma
    for _ in range(30):
        g_mid = (g_lo + g_hi) / 2
        if after(g_mid)[0] < want:
            g_lo = g_mid          # still too dark -> more gamma
        else:
            g_hi = g_mid
    gamma = (g_lo + g_hi) / 2
    _, imin, imax = after(gamma)

    parts = [
        f"colorchannelmixer=rr={g_r:.4f}:gg={g_g:.4f}:bb={g_b:.4f}",
        f"eq=gamma={gamma:.4f}",
        (f"colorlevels=rimin={imin:.5f}:gimin={imin:.5f}:bimin={imin:.5f}"
         f":rimax={imax:.5f}:gimax={imax:.5f}:bimax={imax:.5f}"
         f":romax={omax:.5f}:gomax={omax:.5f}:bomax={omax:.5f}"),
    ]
    if lut:
        parts.append(f"lut3d=file={lut}:interp=tetrahedral")
    return ",".join(parts)


# --------------------------------------------------------------------------
# apply


def raw_to_pipe(path: Path) -> tuple[bytes, int, int]:
    import rawpy

    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(output_bps=8, use_camera_wb=True,
                              no_auto_bright=True, output_color=rawpy.ColorSpace.sRGB)
    h, w = rgb.shape[:2]
    return rgb.tobytes(), w, h


def process(path: Path, st: Stats, out: Path, tgt: Target, lut: Path | None,
            quality: int, keep_exif: bool,
            local: ls.LocalTarget | None = None) -> ls.LocalPlan | None:
    vf = filter_chain(st, tgt, lut)
    is_raw = path.suffix.lower() in RAW
    plan = None

    if local is not None:
        # Stage 3 needs the graded pixels in memory, so ffmpeg writes raw frames
        # to stdout instead of a file — one decode, one encode, no intermediate.
        if is_raw:
            buf, w, h = raw_to_pipe(path)
            src = {"input": buf}
            head = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-"]
        else:
            w, h = Image.open(path).size  # stored size; ffmpeg runs -noautorotate
            src = {}
            head = ["-noautorotate", "-i", str(path)]
        raw = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", *head, "-vf", vf,
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, stdout=subprocess.PIPE, **src).stdout
        rgb = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        shape = (h, w)
        sky = ls.sky_mask(path, shape, exif_oriented=is_raw)
        subject = ls.subject_mask(path, shape, exif_oriented=is_raw)
        plan = ls.plan(rgb, sky, subject, local)
        Image.fromarray(ls.apply(rgb, sky, subject, plan, local)).save(
            out, quality=max(70, 100 - quality * 3), subsampling=0)
    elif is_raw:
        buf, w, h = raw_to_pipe(path)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                        "-i", "-", "-vf", vf, "-q:v", str(quality), str(out)],
                       input=buf, check=True)
    else:
        # -noautorotate keeps the pixels as stored, so copying the original
        # EXIF (orientation included) stays truthful. Letting ffmpeg rotate AND
        # copying the orientation tag would rotate the image twice.
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-noautorotate",
                        "-i", str(path), "-vf", vf, "-q:v", str(quality), str(out)],
                       check=True)
    if keep_exif and shutil.which("exiftool"):
        tags = ["-TagsFromFile", str(path), "-all:all"]
        if path.suffix.lower() in RAW:
            # rawpy already applied the camera's flip, so the pixels are upright.
            # Copying the RAW's orientation tag on top would rotate them a second
            # time in every viewer. A RAW carries the tag in several IFDs, so
            # write it numerically to all of them ('#' = raw value, no name lookup).
            tags += ["-Orientation#=1", "-IFD0:Orientation#=1"]
        subprocess.run(["exiftool", "-q", "-m", "-overwrite_original", *tags,
                        str(out)], check=False)
    return plan


# --------------------------------------------------------------------------
# LUT authoring


def hald_image(level: int = 8) -> None:
    subprocess.run(["magick", f"hald:{level}", "hald.png"], check=True)


def hald_to_cube(hald: Path, out: Path, title: str = "fotopipe") -> int:
    a = np.asarray(Image.open(hald).convert("RGB"), np.float64) / 255.0
    n = round((a.shape[0] * a.shape[1]) ** (1 / 3))
    if n ** 3 != a.shape[0] * a.shape[1]:
        raise SystemExit(f"{hald} is not a square HALD image")
    flat = a.reshape(-1, 3)  # HALD and .cube both run red fastest
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {n}",
             "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0", ""]
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in flat]
    out.write_text("\n".join(lines) + "\n")
    return n


def pair_to_cube(before: Path, after: Path, out: Path, n: int = 32,
                 title: str = "fotopipe") -> tuple[int, float]:
    """Fit a LUT from a before/after pair — 'I edited this one, do the rest'.

    Only cells the photo actually visits can be learned; the rest are filled by
    diffusion from the neighbours. Coverage is returned so the caller can say
    how much of the LUT is measured and how much is inferred.
    """
    b = np.asarray(Image.open(before).convert("RGB"), np.float32) / 255.0
    a = np.asarray(Image.open(after).convert("RGB"), np.float32) / 255.0
    if b.shape != a.shape:
        raise SystemExit(f"before/after differ in size: {b.shape[:2]} vs {a.shape[:2]}")
    idx = np.clip((b.reshape(-1, 3) * (n - 1)).round().astype(np.int32), 0, n - 1)
    flat = idx[:, 0] + idx[:, 1] * n + idx[:, 2] * n * n
    acc = np.zeros((n ** 3, 3), np.float64)
    cnt = np.zeros(n ** 3, np.float64)
    np.add.at(acc, flat, a.reshape(-1, 3))
    np.add.at(cnt, flat, 1.0)
    seen = cnt > 0
    coverage = float(seen.mean() * 100)

    grid = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1)
    identity = (grid[..., ::-1] / (n - 1)).astype(np.float64).reshape(n ** 3, 3)
    lut = np.where(seen[:, None], acc / np.maximum(cnt, 1)[:, None], identity)

    # diffuse measured cells into unmeasured ones, then blend the whole grid
    # slightly toward identity so extrapolated regions stay sane
    cube = lut.reshape(n, n, n, 3)
    mask = seen.reshape(n, n, n).astype(np.float64)
    for _ in range(max(4, n // 4)):
        num = np.zeros_like(cube)
        den = np.zeros_like(mask)
        for ax in range(3):
            for sh in (1, -1):
                num += np.roll(cube * mask[..., None], sh, axis=ax)
                den += np.roll(mask, sh, axis=ax)
        fill = den > 0
        upd = np.zeros_like(cube)
        upd[fill] = num[fill] / den[fill, None]
        newly = fill & (mask == 0)
        cube[newly] = upd[newly]
        mask[newly] = 1.0

    lut = np.clip(cube.reshape(n ** 3, 3), 0, 1)
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {n}",
             "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0", ""]
    lines += [f"{r:.6f} {g:.6f} {bb:.6f}" for r, g, bb in lut]
    out.write_text("\n".join(lines) + "\n")
    return n, coverage


# --------------------------------------------------------------------------
# CLI


def cmd_batch(args: argparse.Namespace) -> int:
    src = Path(args.folder)
    files = sorted(p for p in src.iterdir()
                   if p.suffix.lower() in JPEG | RAW and not p.name.startswith("."))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"keine Bilder in {src}", file=sys.stderr)
        return 1
    out = Path(args.out or src / "graded")
    out.mkdir(parents=True, exist_ok=True)
    lut = Path(args.look) if args.look else None
    tgt = Target(wb=args.wb, exposure=args.exposure)
    local = None
    if not args.no_local:
        if ls.AVAILABLE:
            local = ls.LocalTarget(strength=args.local_strength)
        else:
            print("Stufe 3 uebersprungen: pyobjc/Vision nicht verfuegbar",
                  file=sys.stderr)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.jobs) as pool:
        stats = list(pool.map(measure, files))
    t_measure = time.perf_counter() - t0

    def one(i: int):
        p, st = files[i], stats[i]
        dst = out / f"{p.stem}.jpg"
        try:
            return process(p, st, dst, tgt, lut, args.quality, not args.no_exif,
                           local)
        except Exception as e:  # noqa: BLE001 - one bad file must not kill the batch
            return f"{p.name}: {type(e).__name__}: {e}"

    t1 = time.perf_counter()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(one, range(len(files))))
    t_apply = time.perf_counter() - t1
    errors = [r for r in results if isinstance(r, str)]
    plans = [(f.name, r) for f, r in zip(files, results)
             if r is not None and not isinstance(r, str)]

    report = {
        "folder": str(src), "out": str(out), "look": str(lut) if lut else None,
        "files": len(files), "errors": errors,
        "seconds": {"measure": round(t_measure, 2), "apply": round(t_apply, 2)},
        "local": {n: asdict(pl) for n, pl in plans if pl.active},
        "images": [dict(name=p.name, **asdict(s)) for p, s in zip(files, stats)],
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))

    lo = np.array([s.p50 for s in stats])
    print(f"{len(files)} Bilder · messen {t_measure:.1f}s · rechnen {t_apply:.1f}s "
          f"· {(t_measure + t_apply) / len(files) * 1000:.0f} ms/Bild")
    print(f"Median-Helligkeit vorher: {lo.min():.0f}–{lo.max():.0f} "
          f"(Spanne {lo.max() - lo.min():.0f})  Ziel {tgt.p50:.0f}")
    touched = [(n, pl) for n, pl in plans if pl.active]
    if local is not None:
        print(f"Stufe 3: {len(touched)}/{len(files)} Bilder lokal korrigiert")
        for n, pl in touched[:5]:
            print(f"  ~ {n}: {pl.describe()}")
        if len(touched) > 5:
            print(f"  ... und {len(touched) - 5} weitere")
    flagged = [(p.name, s) for p, s in zip(files, stats)
               if s.clipped_hi > 2 or s.cast > 9]
    for name, s in flagged[:10]:
        why = []
        if s.clipped_hi > 2:
            why.append(f"{s.clipped_hi:.1f}% ausgefressen")
        if s.cast > 9:
            why.append(f"Farbstich {s.cast:.0f}")
        print(f"  ! {name}: {', '.join(why)}")
    if len(flagged) > 10:
        print(f"  ... und {len(flagged) - 10} weitere")
    for e in errors:
        print(f"  FEHLER {e}", file=sys.stderr)
    print(f"-> {out}")
    return 1 if errors else 0


def cmd_look(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if args.hald:
        hald_image(args.level)
        print(f"hald.png geschrieben ({args.level}). Diesen Farbwuerfel in deinem "
              f"Editor graden, dann:\n  fotopipe look --from-hald hald_graded.png "
              f"-o {out}")
        return 0
    if args.from_hald:
        n = hald_to_cube(Path(args.from_hald), out, args.title)
        print(f"{out} geschrieben — {n}^3 Eintraege, verlustfrei aus dem HALD")
        return 0
    if args.from_pair:
        before, after = (Path(x) for x in args.from_pair)
        n, cov = pair_to_cube(before, after, out, args.size, args.title)
        print(f"{out} geschrieben — {n}^3, {cov:.1f}% der Zellen aus dem Bild "
              f"gemessen, Rest interpoliert")
        if cov < 8:
            print("  ! wenig Abdeckung: ein einzelnes Foto deckt nur seine eigenen "
                  "Farben ab. Fuer einen robusten Look den HALD-Weg nehmen.")
        return 0
    print("nichts zu tun — --hald, --from-hald oder --from-pair angeben",
          file=sys.stderr)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(prog="fotopipe", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("batch", help="Ordner auf einen Look bringen")
    b.add_argument("folder")
    b.add_argument("-o", "--out")
    b.add_argument("-l", "--look", help=".cube LUT")
    b.add_argument("-j", "--jobs", type=int, default=8)
    b.add_argument("-q", "--quality", type=int, default=3,
                   help="ffmpeg JPEG-Qualitaet, 2=beste (Default 3)")
    b.add_argument("--wb", type=float, default=1.0,
                   help="Weissabgleich-Staerke 0..1 (Default 1)")
    b.add_argument("--exposure", type=float, default=0.75,
                   help="Belichtungs-Angleichung 0..1 (Default 0.75)")
    b.add_argument("--limit", type=int)
    b.add_argument("--no-exif", action="store_true")
    b.add_argument("--no-local", action="store_true",
                   help="Stufe 3 (Masken) abschalten")
    b.add_argument("--local-strength", type=float, default=0.7,
                   help="Staerke der lokalen Korrekturen 0..1 (Default 0.7)")
    b.set_defaults(fn=cmd_batch)

    lk = sub.add_parser("look", help="LUT bauen")
    lk.add_argument("-o", "--out", default="look.cube")
    lk.add_argument("--hald", action="store_true", help="Farbwuerfel zum Graden erzeugen")
    lk.add_argument("--level", type=int, default=8)
    lk.add_argument("--from-hald", metavar="PNG")
    lk.add_argument("--from-pair", nargs=2, metavar=("VORHER", "NACHHER"))
    lk.add_argument("--size", type=int, default=32, help="LUT-Kantenlaenge bei --from-pair")
    lk.add_argument("--title", default="fotopipe")
    lk.set_defaults(fn=cmd_look)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
