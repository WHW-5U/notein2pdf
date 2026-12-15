import html
import io
import json
import math
import os
import re
import sqlite3
import struct
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymupdf

INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_name(name: Optional[str], default: str = "untitled") -> str:
    if not name:
        return default
    s = INVALID_CHARS.sub("_", str(name)).strip().rstrip(".")
    return s[:120] if s else default


def parse_protobuf(buf: bytes) -> Dict[int, list]:
    """Minimal protobuf wire-format decoder for Notein ink_stroke_blob."""
    i, n = 0, len(buf)
    fields: Dict[int, list] = {}
    while i < n:
        tag = 0
        shift = 0
        while i < n:
            b = buf[i]
            i += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 0:
            v = 0
            shift = 0
            while i < n:
                b = buf[i]
                i += 1
                v |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
        elif wtype == 1:
            if i + 8 > n:
                break
            v = struct.unpack("<d", buf[i : i + 8])[0]
            i += 8
        elif wtype == 2:
            ln = 0
            shift = 0
            while i < n:
                b = buf[i]
                i += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            v = buf[i : i + ln]
            i += ln
        elif wtype == 5:
            if i + 4 > n:
                break
            v = struct.unpack("<f", buf[i : i + 4])[0]
            i += 4
        else:
            break
        fields.setdefault(fnum, []).append(v)
    return fields


def argb_int_to_rgba(val: Optional[int]) -> Tuple[Tuple[float, float, float], float]:
    if val is None:
        return (0.0, 0.0, 0.0), 1.0
    u32 = val & 0xFFFFFFFF
    a = ((u32 >> 24) & 0xFF) / 255.0
    r = ((u32 >> 16) & 0xFF) / 255.0
    g = ((u32 >> 8) & 0xFF) / 255.0
    b = (u32 & 0xFF) / 255.0
    return (r, g, b), a


def compose_color_to_rgba(val: Optional[int]) -> Tuple[Tuple[float, float, float], float]:
    """Decode Kotlin/Compose 64-bit Color.value (ARGB packed in upper 32 bits)."""
    if val is None:
        return (0.0, 0.0, 0.0), 1.0
    u32 = (val >> 32) & 0xFFFFFFFF
    if u32 == 0 and (val & 0xFFFFFFFF) != 0:
        u32 = val & 0xFFFFFFFF
    a = ((u32 >> 24) & 0xFF) / 255.0
    r = ((u32 >> 16) & 0xFF) / 255.0
    g = ((u32 >> 8) & 0xFF) / 255.0
    b = (u32 & 0xFF) / 255.0
    return (r, g, b), a


def decode_stroke(
    record_json: Optional[str], ink_stroke_blob: Optional[bytes]
) -> Tuple[List[Tuple[float, float, float]], Tuple[float, float, float], float, float, bool, bool]:
    """Return (points[(x, y, pressure)], rgb, alpha, base_width, is_highlighter, has_pressure)."""
    if record_json:
        try:
            d = json.loads(record_json)
        except Exception:
            return [], (0.0, 0.0, 0.0), 1.0, 4.0, False, False
        raw_pts = d.get("points", [])
        pts = [
            (float(p["x"]), float(p["y"]), float(p.get("p", 0.5)))
            for p in raw_pts
            if "x" in p and "y" in p
        ]
        rgb, a = argb_int_to_rgba(d.get("color", -16777216))
        w = float(d.get("width", 4.0))
        stype = d.get("type", 0)
        is_hl = (stype in (2, 9)) or (w >= 25.0)
        if is_hl and a > 0.5:
            a = 0.35
        has_p = (not is_hl) and len(pts) > 0 and any(p[2] < 0.99 for p in pts)
        return pts, rgb, a, w, is_hl, has_p

    if ink_stroke_blob:
        try:
            f = parse_protobuf(ink_stroke_blob)
            if 10 not in f or len(f[10][0]) < 8:
                return [], (0.0, 0.0, 0.0), 1.0, 4.0, False, False
            pts_xy = np.frombuffer(f[10][0], dtype="<f4").reshape(-1, 2)
            m12 = (
                np.frombuffer(f[12][0], dtype="<f4").reshape(3, 3)
                if (12 in f and len(f[12][0]) == 36)
                else np.eye(3, dtype=np.float32)
            )
            m13 = (
                np.frombuffer(f[13][0], dtype="<f4").reshape(3, 3)
                if (13 in f and len(f[13][0]) == 36)
                else np.eye(3, dtype=np.float32)
            )
            hom = np.hstack([pts_xy, np.ones((len(pts_xy), 1), dtype=np.float32)])
            tpts = (hom @ (m13 @ m12).T)[:, :2]
            npts = len(tpts)
            if 11 in f and len(f[11][0]) == npts * 20:
                meta = np.frombuffer(f[11][0], dtype="<f4").reshape(npts, 5)
                pressures = np.clip(meta[:, 2], 0.0, 1.0)
            else:
                pressures = np.full(npts, 0.5, dtype=np.float32)
            pts_list = [
                (float(tpts[i, 0]), float(tpts[i, 1]), float(pressures[i]))
                for i in range(npts)
            ]
            rgb, a = compose_color_to_rgba(f[5][0] if 5 in f else None)
            w = float(f[4][0]) if 4 in f else 4.0
            brush = f.get(7, [b""])[0].decode("utf-8", errors="ignore").lower()
            is_hl = ("highlight" in brush) or ("marker" in brush) or (w >= 25.0)
            if is_hl and a > 0.5:
                a = 0.35
            has_p = (not is_hl) and len(pts_list) > 0 and any(p[2] < 0.99 for p in pts_list)
            return pts_list, rgb, a, w, is_hl, has_p
        except Exception:
            return [], (0.0, 0.0, 0.0), 1.0, 4.0, False, False

    return [], (0.0, 0.0, 0.0), 1.0, 4.0, False, False


def pressure_to_radius(p: float, base_w: float, scale: float, gamma: float = 1.35) -> float:
    """Map stylus pressure [0..1] to half-width in PDF points."""
    p = max(0.0, min(1.0, p))
    if p < 0.04:
        return 0.0
    factor = ((p - 0.03) / 0.97) ** gamma
    return 0.5 * base_w * scale * factor


def draw_pressure_stroke(
    sh,
    pts_xyp: List[Tuple[float, float, float]],
    off_x: float,
    off_y: float,
    scale: float,
    base_w: float,
    rgb: Tuple[float, float, float],
    alpha: float,
    gamma: float = 1.35,
) -> bool:
    """Render a pressure-sensitive stroke as a smooth variable-width vector polygon ribbon."""
    filtered = []
    for x, y, p in pts_xyp:
        sx, sy = (x + off_x) * scale, (y + off_y) * scale
        r = pressure_to_radius(p, base_w, scale, gamma=gamma)
        if not filtered:
            filtered.append([sx, sy, r])
        else:
            dx = sx - filtered[-1][0]
            dy = sy - filtered[-1][1]
            if dx * dx + dy * dy < 0.09:
                if r > filtered[-1][2]:
                    filtered[-1][2] = r
            else:
                filtered.append([sx, sy, r])

    runs = []
    cur = []
    for pt in filtered:
        if pt[2] >= 0.05:
            cur.append(pt)
        else:
            if cur:
                runs.append(cur)
                cur = []
    if cur:
        runs.append(cur)

    drew = False
    for run in runs:
        if len(run) == 1:
            sx, sy, r = run[0]
            if r >= 0.15:
                sh.draw_circle(pymupdf.Point(sx, sy), r)
                sh.finish(color=None, fill=rgb, fill_opacity=alpha)
                drew = True
            continue

        n = len(run)
        radii = [run[i][2] for i in range(n)]
        if n >= 3:
            smooth_r = (
                [radii[0]]
                + [0.25 * radii[i - 1] + 0.5 * radii[i] + 0.25 * radii[i + 1] for i in range(1, n - 1)]
                + [radii[-1]]
            )
        else:
            smooth_r = radii

        left_pts = []
        right_pts = []
        for i in range(n):
            x, y = run[i][0], run[i][1]
            r = smooth_r[i]
            if i == 0:
                tx, ty = run[1][0] - x, run[1][1] - y
            elif i == n - 1:
                tx, ty = x - run[i - 1][0], y - run[i - 1][1]
            else:
                tx, ty = run[i + 1][0] - run[i - 1][0], run[i + 1][1] - run[i - 1][1]
            tlen = math.hypot(tx, ty)
            if tlen < 1e-6:
                nx, ny = 0.0, 1.0
            else:
                nx, ny = -ty / tlen, tx / tlen
            left_pts.append(pymupdf.Point(x + nx * r, y + ny * r))
            right_pts.append(pymupdf.Point(x - nx * r, y - ny * r))

        poly = left_pts + list(reversed(right_pts))
        sh.draw_polyline(poly)
        sh.finish(color=None, fill=rgb, fill_opacity=alpha, closePath=True)
        if smooth_r[0] >= 0.2:
            sh.draw_circle(pymupdf.Point(run[0][0], run[0][1]), smooth_r[0])
            sh.finish(color=None, fill=rgb, fill_opacity=alpha)
        if smooth_r[-1] >= 0.2:
            sh.draw_circle(pymupdf.Point(run[-1][0], run[-1][1]), smooth_r[-1])
            sh.finish(color=None, fill=rgb, fill_opacity=alpha)
        drew = True
    return drew


def convert_in_bytes_to_pdf(
    in_bytes: bytes,
    out_pdf_path: str,
    pressure_gamma: float = 1.35,
    note_id_to_pdf: Optional[Dict[str, str]] = None,
) -> Tuple[int, str]:
    """Convert raw bytes of a Notein .in file to a vector PDF. Returns (page_count, status)."""
    with zipfile.ZipFile(io.BytesIO(in_bytes), "r") as izf:
        names = izf.namelist()
        db_list = [x for x in names if x.endswith("_db")]
        if not db_list:
            return 0, "NO_DB"
        db_name = db_list[0]

        pdf_names = [x for x in names if x.startswith("note_pdf_")]
        src_pdf = None
        if pdf_names:
            pdf_raw = izf.read(pdf_names[0])
            if pdf_raw.startswith(b"%PDF-"):
                src_pdf = pymupdf.open(stream=pdf_raw, filetype="pdf")

        img_map = {}
        for x in names:
            if x.startswith("note_image_"):
                base = x[len("note_image_") :]
                img_id = os.path.splitext(base)[0]
                img_map[img_id] = izf.read(x)

        with tempfile.TemporaryDirectory() as td:
            for x in names:
                if x.startswith(db_name):
                    with open(os.path.join(td, x), "wb") as f:
                        f.write(izf.read(x))
            con = sqlite3.connect(os.path.join(td, db_name))
            cur = con.cursor()

            nc = cur.execute("SELECT page_list, unbounded_note FROM NoteContentEntity LIMIT 1").fetchone()
            page_list = json.loads(nc[0]) if nc and nc[0] else []

            visible_layers = set()
            try:
                for lid, vis in cur.execute("SELECT id, visible FROM PageLayerEntity").fetchall():
                    if vis:
                        visible_layers.add(lid)
            except Exception:
                pass

            pages_db = {}
            cols = [r[1] for r in cur.execute("PRAGMA table_info(PageEntity)").fetchall()]
            has_rot = "rotation_direction_index" in cols
            sel_cols = (
                "id, paper_spec, page_orientation, paper_padding, unbounded, source, is_in_trash_bin"
                + (", rotation_direction_index" if has_rot else ", 0")
            )
            for r in cur.execute(f"SELECT {sel_cols} FROM PageEntity").fetchall():
                pages_db[r[0]] = {
                    "paper_spec": json.loads(r[1]) if r[1] else {},
                    "orientation": r[2] or "VERTICAL",
                    "padding": json.loads(r[3]) if r[3] else {"left": 0, "top": 0, "right": 0, "bottom": 0},
                    "unbounded": bool(r[4]),
                    "source": r[5],
                    "trash": bool(r[6]),
                    "rot_idx": r[7] or 0,
                }

            scols = [r[1] for r in cur.execute("PRAGMA table_info(StrokeEntity)").fetchall()]
            has_blob = "ink_stroke_blob" in scols
            strokes_by_page = {}
            q_stroke = (
                "SELECT page_id, layer_id, record_json, "
                + ("ink_stroke_blob" if has_blob else "NULL")
                + " FROM StrokeEntity ORDER BY creation_time ASC"
            )
            for pid, lid, rj, ib in cur.execute(q_stroke).fetchall():
                if visible_layers and lid and lid not in visible_layers:
                    continue
                strokes_by_page.setdefault(pid, []).append((rj, ib))

            shapes_by_page = {}
            try:
                for pid, lid, color, width, pts_str, stype, fill_op in cur.execute(
                    "SELECT page_id, layer_id, color, width, points, type, opacity_of_fill_color "
                    "FROM ShapeEntity ORDER BY creation_time ASC"
                ).fetchall():
                    if visible_layers and lid and lid not in visible_layers:
                        continue
                    shapes_by_page.setdefault(pid, []).append((color, width, pts_str, stype, fill_op))
            except Exception:
                pass

            images_by_page = {}
            link_ref_images = {}
            try:
                for iid, uri, l, t, r, b, rot, pid, lid in cur.execute(
                    "SELECT id, uri, left, top, right, bottom, rotation, page_id, layer_id "
                    "FROM ImageEntity ORDER BY creation_time ASC"
                ).fetchall():
                    if pid == "link_ref":
                        link_ref_images[iid] = (iid, uri, l, t, r, b, rot or 0.0)
                        continue
                    if visible_layers and lid and lid not in visible_layers:
                        continue
                    images_by_page.setdefault(pid, []).append((iid, uri, l, t, r, b, rot or 0.0))
            except Exception:
                pass

            textboxes_by_page = {}
            link_ref_textboxes = {}
            try:
                for tid, pid, lid, txt, tsize, color, l, t, r, b in cur.execute(
                    "SELECT id, page_id, layer_id, text, text_size, default_text_color, left, top, right, bottom "
                    "FROM TextBoxEntity ORDER BY creation_time ASC"
                ).fetchall():
                    if pid == "link_ref":
                        link_ref_textboxes[tid] = (txt, tsize, color, l, t, r, b)
                        continue
                    if visible_layers and lid and lid not in visible_layers:
                        continue
                    textboxes_by_page.setdefault(pid, []).append((txt, tsize, color, l, t, r, b))
            except Exception:
                pass

            # Resolve Notein DualLinkRefEntity (cross-note cropped screenshot excerpts + hyperlinks)
            duallinks_by_page = {}
            try:
                for dl_id, pid, item_id, src_id, src_note_id, bounds_str, dl_l, dl_t, dl_r, dl_b in cur.execute(
                    "SELECT id, page_id, item_id, source_id, source_note_id, bounds, left, top, right, bottom "
                    "FROM DualLinkRefEntity ORDER BY creation_time ASC"
                ).fetchall():
                    if not pid:
                        continue
                    # Attach the referenced image or textbox onto the actual page_id
                    rect_tuple = None
                    if item_id in link_ref_images:
                        img_entry = link_ref_images[item_id]
                        images_by_page.setdefault(pid, []).append(img_entry)
                        rect_tuple = (img_entry[2], img_entry[3], img_entry[4], img_entry[5])
                    elif item_id in link_ref_textboxes:
                        tb_entry = link_ref_textboxes[item_id]
                        textboxes_by_page.setdefault(pid, []).append(tb_entry)
                        rect_tuple = (tb_entry[3], tb_entry[4], tb_entry[5], tb_entry[6])
                    elif bounds_str:
                        try:
                            bd = json.loads(bounds_str)
                            rect_tuple = (float(bd["left"]), float(bd["top"]), float(bd["right"]), float(bd["bottom"]))
                        except Exception:
                            rect_tuple = (dl_l, dl_t, dl_r, dl_b)
                    if rect_tuple and src_note_id:
                        duallinks_by_page.setdefault(pid, []).append((rect_tuple, src_note_id, src_id))
            except Exception:
                pass

            quotes_by_page = {}
            try:
                for pid, lid, qtype, color, rect_list_str in cur.execute(
                    "SELECT page_id, layer_id, type, color, rect_list FROM QuoteEntity"
                ).fetchall():
                    if visible_layers and lid and lid not in visible_layers:
                        continue
                    quotes_by_page.setdefault(pid, []).append((qtype, color, rect_list_str))
            except Exception:
                pass

            con.close()

        out_doc = pymupdf.open()
        scale = 72.0 / 150.0  # Notein coordinates are 150 DPI (A4 = 1240 x 1754)
        pdf_page_idx = 0

        for pid in page_list:
            pinfo = pages_db.get(pid)
            if not pinfo or pinfo["trash"]:
                continue

            spec = pinfo["paper_spec"]
            pw = float(spec.get("preciseWidth") or spec.get("width") or 1240)
            ph = float(spec.get("preciseHeight") or spec.get("height") or 1754)
            if pinfo["orientation"] == "HORIZONTAL" and pw < ph:
                pw, ph = ph, pw
            elif pinfo["orientation"] == "VERTICAL" and pw > ph:
                pw, ph = ph, pw

            pad = pinfo["padding"]
            pad_l = float(pad.get("left", 0))
            pad_t = float(pad.get("top", 0))
            pad_r = float(pad.get("right", 0))
            pad_b = float(pad.get("bottom", 0))

            decoded_strokes = [decode_stroke(rj, ib) for rj, ib in strokes_by_page.get(pid, [])]
            decoded_strokes = [s for s in decoded_strokes if len(s[0]) > 0]

            if pinfo["unbounded"]:
                xs, ys = [], []
                for pts, _, _, _, _, _ in decoded_strokes:
                    for x, y, _ in pts:
                        xs.append(x)
                        ys.append(y)
                for _, _, l, t, r, b, _ in images_by_page.get(pid, []):
                    xs.extend([l, r])
                    ys.extend([t, b])
                for _, _, _, l, t, r, b in textboxes_by_page.get(pid, []):
                    xs.extend([l, r])
                    ys.extend([t, b])
                if xs and ys:
                    margin = 80.0
                    min_x, max_x = min(xs) - margin, max(xs) + margin
                    min_y, max_y = min(ys) - margin, max(ys) + margin
                else:
                    min_x, min_y, max_x, max_y = 0.0, 0.0, pw, ph
                canvas_w = max(200.0, max_x - min_x)
                canvas_h = max(200.0, max_y - min_y)
                off_x, off_y = -min_x, -min_y
            else:
                min_x, min_y = 0.0, 0.0
                max_x = pw + pad_l + pad_r
                max_y = ph + pad_t + pad_b
                for pts, _, _, _, _, _ in decoded_strokes:
                    for x, y, _ in pts:
                        if x < min_x:
                            min_x = x - 10.0
                        if y < min_y:
                            min_y = y - 10.0
                        if x > max_x:
                            max_x = x + 10.0
                        if y > max_y:
                            max_y = y + 10.0
                for _, _, l, t, r, b, _ in images_by_page.get(pid, []):
                    if l < min_x:
                        min_x = l - 10.0
                    if t < min_y:
                        min_y = t - 10.0
                    if r > max_x:
                        max_x = r + 10.0
                    if b > max_y:
                        max_y = b + 10.0
                canvas_w = max_x - min_x
                canvas_h = max_y - min_y
                off_x, off_y = -min_x, -min_y

            page = out_doc.new_page(width=canvas_w * scale, height=canvas_h * scale)

            if pinfo["source"] == 2 and src_pdf is not None and pdf_page_idx < len(src_pdf):
                dest_rect = pymupdf.Rect(
                    (off_x + pad_l) * scale,
                    (off_y + pad_t) * scale,
                    (off_x + pad_l + pw) * scale,
                    (off_y + pad_t + ph) * scale,
                )
                try:
                    page.show_pdf_page(dest_rect, src_pdf, pdf_page_idx)
                except Exception:
                    pass
                pdf_page_idx += 1

            for qtype, color, rect_list_str in quotes_by_page.get(pid, []):
                if not rect_list_str:
                    continue
                try:
                    rects = json.loads(rect_list_str)
                    rgb, a = argb_int_to_rgba(color)
                    sh = page.new_shape()
                    for rc in rects:
                        r_box = pymupdf.Rect(
                            (rc["left"] + off_x) * scale,
                            (rc["top"] + off_y) * scale,
                            (rc["right"] + off_x) * scale,
                            (rc["bottom"] + off_y) * scale,
                        )
                        sh.draw_rect(r_box)
                    sh.finish(color=None, fill=rgb, fill_opacity=min(a, 0.35))
                    sh.commit()
                except Exception:
                    pass

            for iid, uri, l, t, r, b, rot in images_by_page.get(pid, []):
                img_bytes = img_map.get(iid)
                if not img_bytes and uri:
                    base_id = os.path.splitext(os.path.basename(uri))[0]
                    img_bytes = img_map.get(base_id)
                if img_bytes:
                    rect = pymupdf.Rect(
                        (l + off_x) * scale,
                        (t + off_y) * scale,
                        (r + off_x) * scale,
                        (b + off_y) * scale,
                    )
                    if rect.width > 1 and rect.height > 1:
                        try:
                            page.insert_image(rect, stream=img_bytes)
                        except Exception:
                            pass

            for is_hl_pass in (True, False):
                sh = page.new_shape()
                drew_any = False
                for pts, rgb, a, w, is_hl, has_p in decoded_strokes:
                    if is_hl != is_hl_pass:
                        continue
                    if has_p and not is_hl:
                        if draw_pressure_stroke(
                            sh, pts, off_x, off_y, scale, w, rgb, a, gamma=pressure_gamma
                        ):
                            drew_any = True
                    else:
                        spts = [
                            pymupdf.Point((x + off_x) * scale, (y + off_y) * scale)
                            for x, y, _ in pts
                        ]
                        if len(spts) == 1:
                            sh.draw_circle(spts[0], max(0.5, w * scale * 0.5))
                            sh.finish(color=None, fill=rgb, fill_opacity=a)
                        else:
                            sh.draw_polyline(spts)
                            sh.finish(
                                color=rgb,
                                width=max(0.4, w * scale),
                                stroke_opacity=a,
                                lineCap=1,
                                lineJoin=1,
                            )
                        drew_any = True
                if drew_any:
                    sh.commit()

            for color, width, pts_str, stype, fill_op in shapes_by_page.get(pid, []):
                if not pts_str:
                    continue
                try:
                    pts_raw = json.loads(pts_str)
                    spts = [
                        pymupdf.Point((p["x"] + off_x) * scale, (p["y"] + off_y) * scale)
                        for p in pts_raw
                        if "x" in p and "y" in p
                    ]
                    if len(spts) >= 2:
                        rgb, a = argb_int_to_rgba(color)
                        sh = page.new_shape()
                        sh.draw_polyline(spts)
                        sh.finish(
                            color=rgb,
                            width=max(0.5, float(width or 4.0) * scale * 0.55),
                            stroke_opacity=a,
                            lineCap=1,
                            lineJoin=1,
                        )
                        sh.commit()
                except Exception:
                    pass

            for txt, tsize, color, l, t, r, b in textboxes_by_page.get(pid, []):
                if not txt:
                    continue
                clean_txt = html.unescape(re.sub(r"<[^>]+>", "", txt)).strip()
                if not clean_txt:
                    continue
                rgb, _ = argb_int_to_rgba(color)
                rect = pymupdf.Rect(
                    (l + off_x) * scale,
                    (t + off_y) * scale,
                    (r + off_x) * scale,
                    (b + off_y) * scale,
                )
                fs = max(6.0, float(tsize or 18.0) * scale * 0.7)
                try:
                    page.insert_textbox(rect, clean_txt, fontsize=fs, fontname="china-s", color=rgb)
                except Exception:
                    pass

            # Insert clickable cross-document PDF links for DualLinkRefEntity
            if note_id_to_pdf and pid in duallinks_by_page:
                out_dir_cur = os.path.dirname(os.path.abspath(out_pdf_path))
                for (l, t, r, b), src_note_id, src_id in duallinks_by_page[pid]:
                    target_pdf = note_id_to_pdf.get(src_note_id)
                    if not target_pdf:
                        continue
                    try:
                        rel_target = os.path.relpath(os.path.abspath(target_pdf), out_dir_cur).replace("\\", "/")
                        link_rect = pymupdf.Rect(
                            (l + off_x) * scale,
                            (t + off_y) * scale,
                            (r + off_x) * scale,
                            (b + off_y) * scale,
                        )
                        if link_rect.width > 1 and link_rect.height > 1:
                            page.insert_link(
                                {
                                    "kind": pymupdf.LINK_GOTOR,
                                    "from": link_rect,
                                    "file": rel_target,
                                    "page": 0,
                                }
                            )
                    except Exception:
                        pass

        if src_pdf is not None:
            src_pdf.close()

        if len(out_doc) == 0:
            out_doc.close()
            return 0, "EMPTY"

        parent = os.path.dirname(os.path.abspath(out_pdf_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        out_doc.save(out_pdf_path, deflate=True)
        n_pages = len(out_doc)
        out_doc.close()
        return n_pages, "OK"


def convert_single_in_file(
    in_path: str, out_pdf_path: str, pressure_gamma: float = 1.35
) -> Tuple[int, str]:
    with open(in_path, "rb") as f:
        return convert_in_bytes_to_pdf(f.read(), out_pdf_path, pressure_gamma=pressure_gamma)


def _worker_zip_entry(args):
    zip_path, entry_name, out_pdf_path, gamma, note_id_to_pdf = args
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            in_bytes = zf.read(entry_name)
        npg, status = convert_in_bytes_to_pdf(
            in_bytes, out_pdf_path, pressure_gamma=gamma, note_id_to_pdf=note_id_to_pdf
        )
        return (entry_name, out_pdf_path, npg, status)
    except Exception as e:
        return (entry_name, out_pdf_path, 0, f"ERR: {e}")


def convert_backup_zip(
    zip_path: str,
    out_root: str,
    workers: int = 4,
    pressure_gamma: float = 1.35,
    include_trash: bool = True,
) -> dict:
    """Batch-convert a Notein full backup .zip, deduplicating snapshots and restoring folder.tree."""
    t0 = time.time()
    os.makedirs(out_root, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        folder_map = {}
        ft_entries = [n for n in zf.namelist() if n.endswith("folder.tree")]
        if ft_entries:
            with zipfile.ZipFile(io.BytesIO(zf.read(ft_entries[0])), "r") as ftz:
                if "folder_tree.json" in ftz.namelist():
                    folders = json.loads(ftz.read("folder_tree.json").decode("utf-8"))
                    folder_map = {f["id"]: f for f in folders}

        def get_folder_relpath(fid, is_trash=False):
            parts = []
            seen = set()
            cur = fid
            trash_flag = is_trash
            while cur and cur in folder_map and cur not in seen:
                seen.add(cur)
                fobj = folder_map[cur]
                if fobj.get("inTrashBin"):
                    trash_flag = True
                parts.append(sanitize_name(fobj.get("title", "untitled_folder")))
                cur = fobj.get("parentId")
            parts.reverse()
            if trash_flag:
                if not include_trash:
                    return None
                parts = ["_Trash"] + parts
            return os.path.join(*parts) if parts else ""

        in_files = [n for n in zf.namelist() if n.endswith(".in")]
        best_by_uuid = {}
        for entry in in_files:
            info = zf.getinfo(entry)
            try:
                with zipfile.ZipFile(io.BytesIO(zf.read(entry)), "r") as izf:
                    meta = json.loads(izf.read("note_meta.json").decode("utf-8"))
            except Exception:
                continue
            uid = meta.get("id") or entry.split("/")[0]
            score = (
                meta.get("lastModificationTime", 0),
                meta.get("lastOpenedTime", 0),
                info.file_size,
            )
            if uid not in best_by_uuid or score > best_by_uuid[uid][0]:
                best_by_uuid[uid] = (score, entry, meta)

    used_paths = set()
    note_id_to_pdf: Dict[str, str] = {}
    planned = []
    for uid, (_, entry, meta) in best_by_uuid.items():
        rel_dir = get_folder_relpath(meta.get("parentId"), meta.get("inTrashBin", False))
        if rel_dir is None:
            continue
        title = sanitize_name(meta.get("title") or os.path.splitext(os.path.basename(entry))[0])
        base_out = os.path.join(out_root, rel_dir, f"{title}.pdf")
        out_path = base_out
        idx = 2
        while out_path.lower() in used_paths:
            out_path = os.path.join(out_root, rel_dir, f"{title}_{idx}.pdf")
            idx += 1
        used_paths.add(out_path.lower())
        note_id_to_pdf[uid] = out_path
        planned.append((entry, out_path))

    tasks = [(zip_path, entry, out_path, pressure_gamma, note_id_to_pdf) for entry, out_path in planned]

    ok_cnt = 0
    empty_cnt = 0
    err_list = []
    total_pages = 0

    print(f"Found {len(in_files)} .in entries -> {len(tasks)} unique notes. Converting with {workers} workers...")
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_worker_zip_entry, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            entry, out_p, npg, status = fut.result()
            if status == "OK":
                ok_cnt += 1
                total_pages += npg
            elif status == "EMPTY":
                empty_cnt += 1
            else:
                err_list.append((entry, out_p, status))
            if i % 50 == 0 or i == len(tasks):
                print(
                    f"[{i}/{len(tasks)}] OK={ok_cnt} Empty={empty_cnt} Err={len(err_list)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    report_path = os.path.join(out_root, "_conversion_report.txt")
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write(f"Total unique notes: {len(tasks)}\n")
        rf.write(f"Converted OK: {ok_cnt}\n")
        rf.write(f"Total PDF pages: {total_pages}\n")
        rf.write(f"Empty skipped: {empty_cnt}\n")
        rf.write(f"Errors: {len(err_list)}\n")
        rf.write(f"Elapsed: {time.time() - t0:.1f}s\n\n")
        for e in err_list:
            rf.write(f"{e[0]} -> {e[2]}\n")

    return {
        "total": len(tasks),
        "ok": ok_cnt,
        "pages": total_pages,
        "empty": empty_cnt,
        "errors": len(err_list),
        "elapsed": round(time.time() - t0, 2),
        "report": report_path,
    }
