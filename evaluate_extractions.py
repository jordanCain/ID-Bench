#!/usr/bin/env python3
"""Compare extracted ID fields with local answer keys and write an offline report."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

RULE_VERSION = "1.0"
STATES = {
    "arizona": "AZ", "california": "CA", "nevada": "NV",
    "north_carolina": "NC", "pennsylvania": "PA", "south_dakota": "SD",
    "utah": "UT", "washington_dc": "DC", "west_virginia": "WV",
    "wisconsin": "WI",
}
FIELD_WEIGHTS = {
    "name": 3, "address": 1, "birthday": 3, "gender": 1, "class": 1,
    "issue_date": 1, "expire_date": 3, "height": 3, "weight": 1,
    "eye_color": 1, "hair_color": 1, "license_number": 1,
}
FIELD_CODES = {
    "name": ("list_1", "list_2"), "address": ("list_8f", "list_8s", "list_8fs"),
    "birthday": ("list_3",), "gender": ("list_15",), "class": ("list_9",),
    "issue_date": ("list_4a",), "expire_date": ("list_4b",),
    "height": ("list_16",), "weight": ("list_17",), "eye_color": ("list_18",),
    "hair_color": ("list_19",), "license_number": ("list_4d",),
}
# Add a reviewed exception as (state, "*") for a state-wide rule, or
# (state, stem) for one card. Each field maps to (visible, reason).
# Keep reasons tied to a checked card/annotation discrepancy. No exceptions are
# needed for the current selected samples.
VISIBILITY_OVERRIDES: dict[tuple[str, str], dict[str, tuple[bool, str]]] = {}
SCHEMA = (
    "name", "address", "birthday", "gender", "ethnicity", "class", "issue_date",
    "expire_date", "height", "weight", "eye_color", "hair_color", "is_donor",
    "is_veteran", "license_number",
)
BOOLEAN_FIELDS = {"is_donor", "is_veteran"}


def normalize_text(value: str) -> str:
    """Casefold, collapse whitespace, and remove punctuation without joining words."""
    value = re.sub(r"\s+", " ", value.casefold()).strip()
    # Replacing punctuation with a space preserves boundaries in e.g. "A-B" vs "AB".
    value = "".join(" " if unicodedata.category(char).startswith("P") else char for char in value)
    return re.sub(r"\s+", " ", value).strip()


def parse_height(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    s = value.strip().casefold().replace("′", "'").replace("’", "'").replace("″", '"').replace("”", '"')
    match = re.fullmatch(r"\s*(\d+)\s*(?:'+|ft\.?|feet)\s*(?:[- ]\s*)?(\d+)\s*(?:[\"']+|in\.?|inches)?\s*", s)
    if not match:
        return None
    feet, inches = map(int, match.groups())
    if inches >= 12:
        return None
    return feet * 12 + inches


def compare(field: str, expected: object, actual: object) -> bool:
    if not isinstance(expected, str) or not isinstance(actual, str):
        return False
    if field == "height":
        left, right = parse_height(expected), parse_height(actual)
        return left is not None and right is not None and left == right
    if not actual.strip():
        return not normalize_text(expected)
    return normalize_text(expected) == normalize_text(actual)


def validate_record(data: object, path: Path) -> tuple[dict | None, str | None]:
    if not isinstance(data, dict):
        return None, f"Expected a JSON object, got {type(data).__name__}"
    missing = [field for field in SCHEMA if field not in data]
    extra = [field for field in data if field not in SCHEMA]
    if missing or extra:
        details = []
        if missing: details.append("missing fields: " + ", ".join(missing))
        if extra: details.append("unexpected fields: " + ", ".join(extra))
        return None, "; ".join(details)
    for field in SCHEMA:
        expected_type = bool if field in BOOLEAN_FIELDS else str
        if not isinstance(data[field], expected_type):
            return None, f"{field} must be {expected_type.__name__}, got {type(data[field]).__name__}"
    return data, None


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def image_dimensions(path: Path) -> tuple[int | None, int | None]:
    # Read common JPEG/PNG dimensions without adding a dependency.
    try:
        data = path.read_bytes()
        if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
            return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        if data[:2] == b"\xff\xd8":
            i = 2
            while i + 9 < len(data):
                if data[i] != 0xFF: i += 1; continue
                marker = data[i + 1]; i += 2
                if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7: continue
                length = int.from_bytes(data[i:i + 2], "big")
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    return int.from_bytes(data[i + 5:i + 7], "big"), int.from_bytes(data[i + 3:i + 5], "big")
                i += length
    except OSError:
        pass
    return None, None


def resolve_visibility(annotation: object, state: str, stem: str):
    """Return eligible fields and exclusions after applying reviewed overrides."""
    eligible, excluded = [], {}
    if not isinstance(annotation, dict):
        return eligible, excluded
    state_overrides = VISIBILITY_OVERRIDES.get((state, "*"), {})
    image_overrides = VISIBILITY_OVERRIDES.get((state, stem), {})
    for field, codes in FIELD_CODES.items():
        present = any(code in annotation and isinstance(annotation[code], dict) for code in codes)
        visible = present
        reason = "No mapped annotation field code (" + ", ".join(codes) + ")"
        for override in (state_overrides.get(field), image_overrides.get(field)):
            if override is not None:
                visible, reason = override
        if visible:
            eligible.append(field)
        else:
            excluded[field] = reason
    return eligible, excluded


def discover(images: Path, results: Path, keys_root: Path, annotations_root: Path, report: Path):
    image_paths = sorted(p for p in images.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
    output_paths = sorted(p for p in results.rglob("*.json") if p.is_file())
    key_cache, annotation_cache = {}, {}
    image_rel_stems = set()
    cases = []
    for image in image_paths:
        rel = image.relative_to(images)
        parts = rel.parts
        if len(parts) != 4:
            continue
        state, background, preset, filename = parts
        stem = Path(filename).stem
        image_rel_stems.add((state, background, preset, stem))
        key_path = keys_root / state / f"{stem}.json"
        local_key_exists = key_path.is_file()
        key, key_error = read_json(key_path) if local_key_exists else (None, "Local answer key is missing")
        if key is not None:
            key, key_error = validate_record(key, key_path)
        ann_path = None
        annotation = None
        annotation_error = None
        if state not in STATES:
            annotation_error = f"No annotation state mapping for {state}"
        else:
            ann_path = annotations_root / STATES[state] / "meta" / "detailed_with_fraud_info" / f"{STATES[state]}_original_annotation.json"
            if state not in annotation_cache:
                raw, err = read_json(ann_path)
                annotation_cache[state] = (raw if isinstance(raw, dict) else None, err or (None if isinstance(raw, dict) else "Annotation file is not an object"))
            annotation_map, ann_load_error = annotation_cache[state]
            if ann_load_error:
                annotation_error = f"{ann_path}: {ann_load_error}"
            else:
                annotation = annotation_map.get(f"{stem}.png")
                if annotation is None:
                    annotation_error = f"No annotation entry for {stem}.png in {ann_path}"
        result_path = results / state / background / preset / f"{stem}.json"
        extraction = None
        extraction_error = None
        if result_path.is_file():
            raw, extraction_error = read_json(result_path)
            if extraction_error is None:
                extraction, extraction_error = validate_record(raw, result_path)
        else:
            extraction_error = "Missing extraction JSON"

        eligible, excluded = [], {}
        if annotation_error is None:
            if isinstance(annotation, dict):
                eligible, excluded = resolve_visibility(annotation, state, stem)
            else:
                annotation_error = f"Annotation entry for {stem}.png is not an object"
        fields = []
        if key is not None:
            for field, weight in FIELD_WEIGHTS.items():
                if field in eligible:
                    expected, actual = key[field], extraction[field] if extraction else None
                    correct = compare(field, expected, actual) if extraction else False
                    fields.append({"field": field, "weight": weight, "status": "correct" if correct else "incorrect", "expected": expected, "actual": actual})
                else:
                    fields.append({"field": field, "weight": weight, "status": "excluded", "expected": key[field], "actual": extraction[field] if extraction else None, "reason": excluded.get(field, annotation_error or "No local key")})
        else:
            for field, weight in FIELD_WEIGHTS.items():
                fields.append({"field": field, "weight": weight, "status": "unscored", "expected": None, "actual": extraction[field] if extraction else None, "reason": key_error or "No local key"})
        width, height = image_dimensions(image)
        card = Path("samples") / "photos" / state / f"{stem}.png"
        case = {
            "id": f"{state}/{background}/{preset}/{stem}", "state": state, "background": background, "preset": preset,
            "stem": stem, "image": os.path.relpath(image, report.parent), "card": os.path.relpath(card, report.parent) if card.is_file() else None,
            "width": width, "height": height, "keyPath": str(key_path), "annotationPath": str(ann_path) if ann_path else None,
            "resultPath": str(result_path), "hasKey": key is not None, "localKeyExists": local_key_exists,
            "keyStatus": "valid" if key is not None else ("invalid" if local_key_exists else "missing"), "hasAnnotation": annotation_error is None,
            "extractionStatus": "valid" if extraction else ("missing" if not result_path.is_file() else "invalid"),
            "extractionError": extraction_error, "annotationError": annotation_error, "keyError": key_error,
            "eligibleCount": len(eligible), "fields": fields,
        }
        cases.append(case)
    expected_set = {(c["state"], c["background"], c["preset"], c["stem"]) for c in cases}
    unexpected = []
    for path in output_paths:
        rel = path.relative_to(results)
        if len(rel.parts) != 4 or (rel.parts[0], rel.parts[1], rel.parts[2], path.stem) not in expected_set:
            unexpected.append(str(rel))
    return cases, unexpected, len(image_paths)


def totals(cases):
    records = [c for c in cases if c["hasKey"] and c["hasAnnotation"] and c["eligibleCount"] > 0]
    fields = [f for c in records for f in c["fields"] if f["status"] in {"correct", "incorrect"}]
    correct = sum(f["status"] == "correct" for f in fields)
    weighted_correct = sum(f["weight"] for f in fields if f["status"] == "correct")
    weighted_total = sum(f["weight"] for f in fields)
    whole = sum(all(f["status"] == "correct" for f in c["fields"] if f["status"] in {"correct", "incorrect"}) for c in records)
    keyed = sum(c.get("localKeyExists", c["hasKey"]) for c in cases)
    valid = sum(c.get("localKeyExists", c["hasKey"]) and c["extractionStatus"] == "valid" for c in cases)
    return {"fieldsCorrect": correct, "fieldsTotal": len(fields), "recordsCorrect": whole, "recordsTotal": len(records),
            "weightedCorrect": weighted_correct, "weightedTotal": weighted_total, "valid": valid, "keyed": keyed,
            "missing": sum(c.get("localKeyExists", c["hasKey"]) and c["extractionStatus"] == "missing" for c in cases),
            "invalid": sum(c.get("localKeyExists", c["hasKey"]) and c["extractionStatus"] == "invalid" for c in cases)}


def render_html(cases, unexpected, raw_image_count, args):
    report = args.report.resolve()
    grouped = {}
    for dimension, get_key in {
        "state": lambda c: c["state"], "background": lambda c: c["background"], "preset": lambda c: c["preset"],
    }.items():
        grouped[dimension] = sorted({get_key(c) for c in cases})
    payload = {"cases": cases, "unexpected": unexpected, "dimensions": grouped,
               "meta": {"label": args.label, "generated": datetime.now(timezone.utc).isoformat(), "images": raw_image_count,
                        "imageRoot": str(args.images.resolve()), "resultsRoot": str(args.results.resolve()),
                        "keysRoot": str(args.keys_root.resolve()), "annotationsRoot": str(args.annotations_root.resolve()),
                        "ruleVersion": RULE_VERSION}}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = HTML.replace("__DATA__", data)
    report.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=report.name + ".", suffix=".tmp", dir=report.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f: f.write(page)
        os.replace(tmp, report)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Extraction accuracy</title>
<style>
:root{font:15px/1.45 system-ui,sans-serif;color:#202b38;background:#f4f6f8}body{margin:0}header{background:#182b3d;color:white;padding:1.3rem 2rem}main{max-width:1500px;margin:auto;padding:1rem 2rem}.muted{color:#657386}.meta{font-size:.88rem;color:#d4e0eb}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:.8rem;margin:1rem 0}.card,.panel{background:white;border:1px solid #dce3e9;border-radius:9px;padding:1rem}.card strong{display:block;font-size:1.45rem}.grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}.barrow{display:grid;grid-template-columns:130px 1fr 100px;gap:.5rem;align-items:center;margin:.4rem 0}.bar{height:14px;background:#e5ebf0;border-radius:8px;overflow:hidden}.bar i{display:block;height:100%;background:#17846f}.heat{display:flex;flex-wrap:wrap;gap:4px}.heat button{border:1px solid #cad4dc;border-radius:4px;padding:.45rem;color:#172b3a;cursor:pointer}.controls{display:flex;flex-wrap:wrap;gap:.5rem;margin:1rem 0}input,select,button{font:inherit;padding:.45rem;border:1px solid #aab8c3;border-radius:5px;background:white;color:#1d2d3a}button{cursor:pointer}button:focus,input:focus,select:focus{outline:3px solid #63b5df;outline-offset:1px}.cases{display:grid;grid-template-columns:minmax(360px,1fr) minmax(340px,.9fr);gap:1rem}table{width:100%;border-collapse:collapse;font-size:.9rem}th,td{padding:.48rem;text-align:left;border-bottom:1px solid #e4e9ee}th button{font-weight:650;padding:.2rem;border:0}.scroller{max-height:560px;overflow:auto}.row{cursor:pointer}.row:hover,.row[aria-selected=true]{background:#eaf4f6}.ok{color:#13735f}.bad{color:#ae3535}.excluded{color:#69798a}.source img{max-width:100%;max-height:440px;object-fit:contain;background:#e8edf1}.quality{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:.6rem}.quality>div{background:#f5f7f9;padding:.7rem;border-radius:6px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.78rem}.pager{display:flex;gap:.5rem;align-items:center;margin:.5rem 0}@media(max-width:900px){.grid,.cases{grid-template-columns:1fr}main{padding:.8rem}}
</style></head><body><header><h1>Extraction accuracy</h1><div id="headerMeta" class="meta"></div></header><main>
<section class="cards" id="summary" aria-label="Summary metrics"></section>
<section class="grid"><div class="panel"><h2>Accuracy by state</h2><div id="states"></div></div><div class="panel"><h2>State by background</h2><label>Measure <select id="heatMeasure"><option value="field">Field accuracy</option><option value="record">Whole-record accuracy</option><option value="weighted">Weighted accuracy</option></select></label><div id="stateHeat" class="heat"></div></div><div class="panel"><h2>Background by preset</h2><label>Measure <select id="heat2Measure"><option value="field">Field accuracy</option><option value="record">Whole-record accuracy</option><option value="weighted">Weighted accuracy</option></select></label><div id="presetHeat" class="heat"></div></div><div class="panel"><h2>Field accuracy</h2><div id="fieldBars"></div></div></section>
<section class="panel"><h2>Cases</h2><div class="controls"><input id="search" type="search" placeholder="Search state, card, values…" aria-label="Search cases"><select id="state"><option value="">All states</option></select><select id="background"><option value="">All backgrounds</option></select><select id="preset"><option value="">All presets</option></select><select id="field"><option value="">All fields</option></select><select id="status"><option value="">All statuses</option><option>correct</option><option>incorrect</option><option>excluded</option><option>missing</option><option>invalid</option><option>unscored</option></select><label><input type="checkbox" id="failures"> Failures only</label></div><div class="cases"><div><div class="scroller"><table><thead><tr><th><button data-sort="id">State / card ↕</button></th><th><button data-sort="background">Background ↕</button></th><th><button data-sort="preset">Preset ↕</button></th><th><button data-sort="extractionStatus">Result ↕</button></th><th><button data-sort="eligibleCount">Fields ↕</button></th></tr></thead><tbody id="rows"></tbody></table></div><div class="pager"><button id="prev">Previous</button><span id="pageInfo"></span><button id="next">Next</button></div></div><article id="detail" aria-live="polite"><p class="muted">Select a case to inspect its image and field comparisons.</p></article></div></section>
<section class="panel"><h2>Data quality</h2><div id="quality" class="quality"></div><h3>Counts by state</h3><div id="qualityByState"></div><h3>Unexpected output files</h3><details><summary id="unexpectedTitle"></summary><pre id="unexpected"></pre></details><h3>Unresolved visibility and missing annotations</h3><div id="unresolved"></div></section></main>
<script id="payload" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('payload').textContent), C=D.cases, fields=['name','address','birthday','gender','class','issue_date','expire_date','height','weight','eye_color','hair_color','license_number'];let page=0,selected=null,sortKey='id',sortDir=1;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const pct=(a,b)=>b?(100*a/b).toFixed(1)+'%':'—';
function aggregate(cases){let fs=cases.flatMap(c=>c.fields.filter(f=>['correct','incorrect'].includes(f.status)));let rs=cases.filter(c=>c.hasKey&&c.hasAnnotation&&c.eligibleCount>0);return {fc:fs.filter(f=>f.status==='correct').length,ft:fs.length,wc:fs.filter(f=>f.status==='correct').reduce((n,f)=>n+f.weight,0),wt:fs.reduce((n,f)=>n+f.weight,0),rc:rs.filter(c=>c.fields.filter(f=>['correct','incorrect'].includes(f.status)).every(f=>f.status==='correct')).length,rt:rs.length,valid:cases.filter(c=>c.localKeyExists&&c.extractionStatus==='valid').length,keyed:cases.filter(c=>c.localKeyExists).length}}
const metric=(a,k)=>k==='field'?[a.fc,a.ft]:k==='record'?[a.rc,a.rt]:[a.wc,a.wt];
function summary(){let a=aggregate(C);document.getElementById('summary').innerHTML=[['Field accuracy',a.fc,a.ft],['Whole-record accuracy',a.rc,a.rt],['Weighted accuracy',a.wc,a.wt],['Extraction coverage',a.valid,a.keyed]].map(([n,x,y])=>`<div class="card"><span>${n}</span><strong>${pct(x,y)}</strong><span>${x.toLocaleString()} / ${y.toLocaleString()}</span></div>`).join('');document.getElementById('headerMeta').textContent=`${D.meta.label} · ${D.meta.images.toLocaleString()} images · rules ${D.meta.ruleVersion} · ${D.meta.generated} · images ${D.meta.imageRoot} · results ${D.meta.resultsRoot} · keys ${D.meta.keysRoot} · annotations ${D.meta.annotationsRoot}`}
function bar(target,label,a,k){let [x,y]=metric(a,k);return `<div class="barrow"><span>${esc(label)}</span><div class="bar" aria-label="${pct(x,y)}"><i style="width:${y?100*x/y:0}%"></i></div><span>${pct(x,y)} (${x}/${y})</span></div>`}
function charts(){const states=D.dimensions.state,backs=D.dimensions.background,presets=D.dimensions.preset;document.getElementById('states').innerHTML=states.map(s=>{let subset=C.filter(c=>c.state===s);return bar('',`${s} · ${subset.length} images`,aggregate(subset),'field')}).join('');document.getElementById('fieldBars').innerHTML=fields.map(f=>{let fs=C.flatMap(c=>c.fields.filter(x=>x.field===f)),sc=fs.filter(x=>x.status==='correct'||x.status==='incorrect'),ok=sc.filter(x=>x.status==='correct').length;return bar('',f,{fc:ok,ft:sc.length},'field')+`<small class="muted">${fs.filter(x=>x.status==='excluded').length} excluded</small>`}).join('');
function heat(id,labels,groups,getCases,measure){document.getElementById(id).innerHTML=labels.map(label=>groups.map(group=>{let subset=getCases(label,group),a=aggregate(subset),[x,y]=metric(a,measure),shade=y?Math.round(230-140*x/y):245;return `<button style="background:rgb(${shade},${Math.min(248,shade+8)},${Math.min(250,shade+10)})" title="${esc(label+' / '+group+': '+x+'/'+y+' fields; '+subset.length+' images')}">${esc(label)} · ${esc(group)}<br>${pct(x,y)} (${x}/${y})<br>n=${subset.length} images</button>`}).join('')).join('')}
const stateHeat=()=>heat('stateHeat',states,backs,(s,b)=>C.filter(c=>c.state===s&&c.background===b),document.getElementById('heatMeasure').value);const presetHeat=()=>heat('presetHeat',backs,presets,(b,p)=>C.filter(c=>c.background===b&&c.preset===p),document.getElementById('heat2Measure').value);stateHeat();presetHeat();document.getElementById('heatMeasure').onchange=stateHeat;document.getElementById('heat2Measure').onchange=presetHeat}
function options(){for(const key of ['state','background','preset'])D.dimensions[key==='background'?'background':key].forEach(v=>document.getElementById(key).insertAdjacentHTML('beforeend',`<option>${esc(v)}</option>`));fields.forEach(v=>document.getElementById('field').insertAdjacentHTML('beforeend',`<option>${esc(v)}</option>`))}
function filtered(){let q=document.getElementById('search').value.toLowerCase(),s=document.getElementById('state').value,b=document.getElementById('background').value,p=document.getElementById('preset').value,f=document.getElementById('field').value,st=document.getElementById('status').value,only=document.getElementById('failures').checked;return C.filter(c=>{let fs=f?c.fields.filter(x=>x.field===f):c.fields;let statuses=fs.map(x=>x.status);let fail=c.extractionStatus!=='valid'||statuses.includes('incorrect')||!c.hasKey||!c.hasAnnotation;return (!s||c.state===s)&&(!b||c.background===b)&&(!p||c.preset===p)&&(!f||fs.length)&&(!st||statuses.includes(st)||st===c.extractionStatus||st==='unscored'&&!c.localKeyExists)&&(!only||fail)&&(!q||JSON.stringify(c).toLowerCase().includes(q))}).sort((a,b)=>String(a[sortKey]).localeCompare(String(b[sortKey]))*sortDir)}
function draw(){let list=filtered(),pages=Math.max(1,Math.ceil(list.length/50));page=Math.min(page,pages-1);let slice=list.slice(page*50,(page+1)*50);document.getElementById('rows').innerHTML=slice.map(c=>`<tr class="row" tabindex="0" aria-selected="${selected===c.id}" data-id="${esc(c.id)}"><td>${esc(c.state)} / ${esc(c.stem)}</td><td>${esc(c.background)}</td><td>${esc(c.preset)}</td><td class="${c.extractionStatus==='valid'?'ok':'bad'}">${esc(c.extractionStatus)}</td><td>${c.fields.filter(f=>f.status==='correct').length}/${c.eligibleCount}</td></tr>`).join('');document.getElementById('pageInfo').textContent=`${list.length.toLocaleString()} cases · page ${page+1} of ${pages}`;document.querySelectorAll('.row').forEach(r=>{r.onclick=()=>show(C.find(c=>c.id===r.dataset.id));r.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();r.click()}}});}
function show(c){selected=c.id;let fieldRows=c.fields.map(f=>`<tr><td>${esc(f.field)}</td><td>${esc(f.status)}</td><td>${f.weight}</td><td>${esc(f.expected)}</td><td>${esc(f.actual)}</td><td>${esc(f.reason||'')}</td></tr>`).join('');let src=esc(c.image);document.getElementById('detail').innerHTML=`<h3>${esc(c.state)} · ${esc(c.background)} · ${esc(c.preset)}</h3><p>${esc(c.stem)} · ${c.width||'?' }×${c.height||'?'}</p><div class="source"><img loading="lazy" src="${src}" alt="Composite image shown to the model"></div><p><a href="${src}" target="_blank">Open composite</a>${c.card?` · <a href="${esc(c.card)}" target="_blank">Original card</a>`:''}</p><p>${esc(c.resultPath)}<br>${esc(c.extractionError||c.annotationError||'')}</p><div class="scroller"><table><thead><tr><th>Field</th><th>Score</th><th>Weight</th><th>Expected</th><th>Actual</th><th>Exclusion reason</th></tr></thead><tbody>${fieldRows}</tbody></table></div>`;draw()}
function quality(){let q=[['Expected images',C.length],['Images with local keys',C.filter(c=>c.localKeyExists).length],['Invalid answer keys',C.filter(c=>c.keyStatus==='invalid').length],['Missing answer keys',C.filter(c=>c.keyStatus==='missing').length],['Missing extraction',C.filter(c=>c.localKeyExists&&c.extractionStatus==='missing').length],['Invalid extraction',C.filter(c=>c.localKeyExists&&c.extractionStatus==='invalid').length],['Out-of-sample images',C.filter(c=>!c.localKeyExists).length],['Missing annotations',C.filter(c=>c.localKeyExists&&!c.hasAnnotation).length],['No eligible fields',C.filter(c=>c.hasKey&&c.hasAnnotation&&!c.eligibleCount).length],['Unexpected outputs',D.unexpected.length]];document.getElementById('quality').innerHTML=q.map(([n,v])=>`<div><b>${esc(n)}</b><br>${v.toLocaleString()}</div>`).join('');document.getElementById('unexpectedTitle').textContent=`${D.unexpected.length} files`;document.getElementById('unexpected').textContent=D.unexpected.join('\\n');let un=C.filter(c=>c.annotationError||c.keyError||c.eligibleCount===0);document.getElementById('unresolved').innerHTML=un.slice(0,300).map(c=>`<div>${esc(c.id)}: ${esc(c.annotationError||c.keyError||'No eligible fields')}</div>`).join('')||'<p>None</p>';let rows=D.dimensions.state.map(s=>{let a=C.filter(c=>c.state===s);return `<tr><td>${esc(s)}</td><td>${a.length}</td><td>${a.filter(c=>c.localKeyExists&&c.extractionStatus==='missing').length}</td><td>${a.filter(c=>c.localKeyExists&&c.extractionStatus==='invalid').length}</td><td>${a.filter(c=>!c.localKeyExists).length}</td><td>${a.filter(c=>c.localKeyExists&&!c.hasAnnotation).length}</td><td>${a.filter(c=>c.hasKey&&c.hasAnnotation&&!c.eligibleCount).length}</td></tr>`}).join('');document.getElementById('qualityByState').innerHTML=`<table><thead><tr><th>State</th><th>Images</th><th>Missing JSON</th><th>Invalid JSON</th><th>Out of sample</th><th>Missing annotation</th><th>No eligible fields</th></tr></thead><tbody>${rows}</tbody></table>`}
['search','state','background','preset','field','status','failures'].forEach(id=>document.getElementById(id).addEventListener('input',()=>{page=0;draw()}));document.querySelectorAll('th button[data-sort]').forEach(b=>b.onclick=()=>{if(sortKey===b.dataset.sort)sortDir*=-1;else{sortKey=b.dataset.sort;sortDir=1}draw()});document.getElementById('prev').onclick=()=>{page=Math.max(0,page-1);draw()};document.getElementById('next').onclick=()=>{page++;draw()};summary();options();charts();quality();draw();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--keys-root", type=Path, required=True)
    parser.add_argument("--annotations-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--label", default="Extraction run")
    args = parser.parse_args(argv)
    for name in ("images", "results", "keys_root", "annotations_root"):
        path = getattr(args, name)
        if not path.is_dir(): parser.error(f"{name.replace('_', '-')} directory does not exist: {path}")
    cases, unexpected, image_count = discover(args.images, args.results, args.keys_root, args.annotations_root, args.report)
    render_html(cases, unexpected, image_count, args)
    m = totals(cases)
    print(f"Report: {args.report}")
    print(f"Coverage: {m['valid']}/{m['keyed']} valid; {m['missing']} missing; {m['invalid']} invalid; {len(unexpected)} unexpected; {sum(not c['hasKey'] for c in cases)} out-of-sample")
    print(f"Field accuracy: {m['fieldsCorrect']}/{m['fieldsTotal']} ({100*m['fieldsCorrect']/m['fieldsTotal'] if m['fieldsTotal'] else 0:.2f}%)")
    print(f"Whole-record accuracy: {m['recordsCorrect']}/{m['recordsTotal']} ({100*m['recordsCorrect']/m['recordsTotal'] if m['recordsTotal'] else 0:.2f}%)")
    print(f"Weighted accuracy: {m['weightedCorrect']}/{m['weightedTotal']} ({100*m['weightedCorrect']/m['weightedTotal'] if m['weightedTotal'] else 0:.2f}%)")


if __name__ == "__main__":
    main()
