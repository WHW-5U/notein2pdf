"""Generate a clean, zero-privacy synthetic Notein (.in) sample file for testing."""

import json
import math
import os
import sqlite3
import tempfile
import zipfile


def make_stroke(sid, page_id, layer_id, pts, color=-16777216, width=7.0, stype=0):
    xs = [p["x"] for p in pts]
    ys = [p["y"] for p in pts]
    rec = {
        "id": sid,
        "type": stype,
        "color": color,
        "width": width,
        "points": pts,
        "layerId": layer_id,
    }
    return (
        sid,
        page_id,
        layer_id,
        1700000000000,
        json.dumps(rec),
        min(xs),
        min(ys),
        max(xs),
        max(ys),
        None,
        None,
    )


def build_sample_in(out_path: str):
    note_id = "00000000-0000-4000-8000-000000000001"
    layer_id = "layer-default"
    p1_id = "page-a4-0001"
    p2_id = "page-unbounded-0002"

    meta = {
        "id": note_id,
        "title": "Synthetic Sample Note",
        "creationTime": 1700000000000,
        "lastModificationTime": 1700000001000,
        "lastOpenedTime": 1700000001000,
        "inTrashBin": False,
        "unboundedNote": False,
        "totalPagesCount": 2,
    }

    with tempfile.TemporaryDirectory() as td:
        db_name = f"note_database_note_{note_id}_db"
        db_path = os.path.join(td, db_name)
        con = sqlite3.connect(db_path)
        cur = con.cursor()

        cur.execute(
            "CREATE TABLE NoteContentEntity (id TEXT PRIMARY KEY, page_list TEXT, unbounded_note INTEGER)"
        )
        cur.execute(
            "CREATE TABLE PageLayerEntity (id TEXT PRIMARY KEY, note_id TEXT, visible INTEGER, name TEXT)"
        )
        cur.execute(
            """CREATE TABLE PageEntity (
                id TEXT PRIMARY KEY, note_id TEXT, paper_spec TEXT, page_orientation TEXT,
                paper_padding TEXT, unbounded INTEGER, source INTEGER, is_in_trash_bin INTEGER,
                rotation_direction_index INTEGER
            )"""
        )
        cur.execute(
            """CREATE TABLE StrokeEntity (
                id TEXT PRIMARY KEY, page_id TEXT, layer_id TEXT, creation_time INTEGER,
                record_json TEXT, left REAL, top REAL, right REAL, bottom REAL,
                ink_stroke_json TEXT, ink_stroke_blob BLOB
            )"""
        )
        cur.execute(
            """CREATE TABLE ShapeEntity (
                id TEXT PRIMARY KEY, page_id TEXT, layer_id TEXT, color INTEGER, width REAL,
                points TEXT, type INTEGER, opacity_of_fill_color REAL, creation_time INTEGER
            )"""
        )
        cur.execute(
            """CREATE TABLE ImageEntity (
                id TEXT PRIMARY KEY, uri TEXT, left REAL, top REAL, right REAL, bottom REAL,
                rotation REAL, page_id TEXT, layer_id TEXT, creation_time INTEGER
            )"""
        )
        cur.execute(
            """CREATE TABLE TextBoxEntity (
                id TEXT PRIMARY KEY, page_id TEXT, layer_id TEXT, text TEXT, text_size REAL,
                default_text_color INTEGER, left REAL, top REAL, right REAL, bottom REAL,
                creation_time INTEGER
            )"""
        )
        cur.execute(
            """CREATE TABLE QuoteEntity (
                id TEXT PRIMARY KEY, page_id TEXT, layer_id TEXT, type INTEGER, color INTEGER,
                rect_list TEXT
            )"""
        )

        cur.execute(
            "INSERT INTO NoteContentEntity VALUES (?, ?, ?)",
            (note_id, json.dumps([p1_id, p2_id]), 0),
        )
        cur.execute(
            "INSERT INTO PageLayerEntity VALUES (?, ?, ?, ?)",
            (layer_id, note_id, 1, "Default"),
        )

        a4_spec = json.dumps(
            {"name": "A4", "width": 1240, "height": 1754, "preciseWidth": 1240.1575, "preciseHeight": 1753.937}
        )
        unb_spec = json.dumps({"name": "Unbounded", "width": 1920, "height": 1920})
        zero_pad = json.dumps({"left": 0, "top": 0, "right": 0, "bottom": 0})

        cur.execute(
            "INSERT INTO PageEntity VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (p1_id, note_id, a4_spec, "VERTICAL", zero_pad, 0, 1, 0, 0),
        )
        cur.execute(
            "INSERT INTO PageEntity VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (p2_id, note_id, unb_spec, "VERTICAL", zero_pad, 1, 1, 0, 0),
        )

        # Page 1: pressure-varying sine wave (black) + translucent cyan highlighter bar + textbox
        wave_pts = []
        for i in range(80):
            t = i / 79.0
            x = 160.0 + t * 920.0
            y = 520.0 + math.sin(t * 4.0 * math.pi) * 90.0
            p = 0.08 + 0.65 * math.sin(t * math.pi)
            wave_pts.append({"x": x, "y": y, "p": p, "action": 0 if i == 0 else 2})

        hl_pts = [
            {"x": 160.0, "y": 300.0, "p": 0.5, "action": 0},
            {"x": 860.0, "y": 300.0, "p": 0.5, "action": 2},
        ]

        # Page 2 (unbounded): diamond + outer circle spanning negative & positive coords
        circle_pts = []
        for i in range(73):
            ang = 2.0 * math.pi * i / 72.0
            x = -120.0 + math.cos(ang) * 260.0
            y = 240.0 + math.sin(ang) * 260.0
            p = 0.30 + 0.30 * abs(math.sin(ang * 2))
            circle_pts.append({"x": x, "y": y, "p": p, "action": 0 if i == 0 else 2})

        cur.execute(
            "INSERT INTO StrokeEntity VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            make_stroke("s-wave", p1_id, layer_id, wave_pts, color=-16777216, width=8.0, stype=0),
        )
        cur.execute(
            "INSERT INTO StrokeEntity VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            make_stroke("s-hl", p1_id, layer_id, hl_pts, color=0xFF93EEFB - (1 << 32), width=42.0, stype=9),
        )
        cur.execute(
            "INSERT INTO StrokeEntity VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            make_stroke("s-circle", p2_id, layer_id, circle_pts, color=0xFFE02020 - (1 << 32), width=7.0, stype=0),
        )

        cur.execute(
            "INSERT INTO TextBoxEntity VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                "tb-1",
                p1_id,
                layer_id,
                "notein2pdf Synthetic Test Note (A4 + Pressure Curve + Unbounded Canvas)",
                28.0,
                -16777216,
                160.0,
                260.0,
                1080.0,
                340.0,
                1700000000000,
            ),
        )

        con.commit()
        con.close()

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("note_meta.json", json.dumps(meta, ensure_ascii=False))
            zf.writestr("note_extra.json", "{}")
            zf.writestr("note_label.json", "[]")
            zf.write(db_path, db_name)

    print(f"Created synthetic sample: {out_path}")


if __name__ == "__main__":
    build_sample_in(os.path.join(os.path.dirname(__file__), "..", "examples", "sample.in"))
