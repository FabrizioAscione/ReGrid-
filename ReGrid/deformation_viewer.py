"""Readable deformation scales and a standalone offline viewer of a saved state."""
import html
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import to_hex


def deformation_scale(coordinates, displacements, sf=None, *, target_ratio=0.03, max_scale=10.0):
    """Limit the largest displayed translation to a fraction of model span."""
    if sf is not None and str(sf).lower() != "auto":
        value = float(sf)
        if not np.isfinite(value) or value < 0:
            raise ValueError("Deformation scale must be finite and nonnegative.")
        return value
    if not (np.isfinite(target_ratio) and 0 < target_ratio <= 1):
        raise ValueError("Deformation target ratio must be in (0, 1].")
    if not (np.isfinite(max_scale) and max_scale > 0):
        raise ValueError("Maximum automatic deformation scale must be positive.")
    xyz = np.asarray(coordinates, dtype=float).reshape((-1, 3))
    disp = np.asarray(displacements, dtype=float).reshape((-1, 3))
    if not len(xyz) or not len(disp):
        return 1.0
    if not np.isfinite(xyz).all() or not np.isfinite(disp).all():
        raise ValueError("Nonfinite coordinates/displacements cannot be plotted.")
    span = float(np.ptp(xyz, axis=0).max())
    maximum = float(np.linalg.norm(disp, axis=1).max())
    if span <= 0 or maximum <= 1e-15:
        return 1.0
    return min(float(max_scale), float(target_ratio) * span / maximum)


def plot_deformation_segment(ax, coordinates, displacements, sf, **style):
    xyz = np.asarray(coordinates, dtype=float)
    disp = np.asarray(displacements, dtype=float)
    shown = xyz + float(sf) * disp
    ax.plot(shown[:, 0], shown[:, 1], shown[:, 2], **style)
    if not hasattr(ax, "_deformation_segments"):
        ax._deformation_segments = []
    ax._deformation_segments.append({
        "p": xyz.tolist(), "u": disp.tolist(),
        "color": to_hex(style.get("color", "black")),
        "width": float(style.get("linewidth", 1.2)),
    })


def finish_deformation_plot(ax, sf, *, target_ratio=0.03, max_scale=10.0, html_path=None):
    segments = getattr(ax, "_deformation_segments", [])
    ax.deformation_scale = float(sf)
    if not segments:
        return ax
    xyz = np.array([p for segment in segments for p in segment["p"]])
    disp = np.array([u for segment in segments for u in segment["u"]])
    auto = deformation_scale(xyz, disp, target_ratio=target_ratio, max_scale=max_scale)
    all_points = np.concatenate((xyz, xyz + float(sf) * disp))
    lo, hi = all_points.min(axis=0), all_points.max(axis=0)
    padding = max(float(np.ptp(all_points, axis=0).max()) * 0.04, 1e-6)
    lo, hi = lo - padding, hi + padding
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi-lo)
    maximum = float(np.linalg.norm(disp, axis=1).max())
    ax.text2D(0.02, 0.98, f"Scala deformata: {float(sf):.3g}x | max |u|: {maximum:.4g}",
              transform=ax.transAxes, va="top", fontsize=9)
    if html_path:
        export_deformation_html(html_path, segments, scale=sf, auto_scale=auto)
    return ax


def export_deformation_html(path, segments, *, scale, auto_scale, title="Deformata interattiva"):
    data = json.dumps({"segments": segments, "scale": float(scale), "auto": float(auto_scale)},
                      allow_nan=False).replace("<", "\\u003c")
    page = r'''<!doctype html>
<html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#193247;font:15px system-ui,sans-serif}
header{padding:18px 24px;background:white;border-bottom:1px solid #d8e2eb}h1{font-size:21px;margin:0 0 5px}
p{margin:0;color:#577083}main{padding:16px 24px}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:14px;background:white;border-radius:10px}
input[type=range]{width:min(36vw,360px)}input[type=number]{width:100px;padding:7px}button{padding:8px 12px;border:1px solid #bbcbd8;border-radius:6px;background:white;color:#193247;cursor:pointer}
button:hover{background:#eaf2f9}canvas{display:block;width:100%;height:70vh;min-height:320px;background:white;margin-top:14px;border:1px solid #d8e2eb;border-radius:10px;touch-action:none}
#info{margin:10px 0;color:#36536a;font-variant-numeric:tabular-nums}.note{font-size:13px}
</style></head><body><header><h1>__TITLE__</h1><p>Regola la scala della deformata. Trascina per ruotare; usa la rotella per lo zoom.</p></header>
<main><div class="controls"><label for="factor">Amplificazione</label><input id="factor" type="number" min="0" step="0.1">
<input id="slider" aria-label="Amplificazione deformata" type="range" min="0" step="0.01">
<button id="auto">Automatica</button><button id="real">Scala reale 1x</button><button id="zero">Indeformata 0x</button><button id="reset">Ripristina vista</button>
<label><input id="reference" type="checkbox" checked> Mostra riferimento indeformato</label></div>
<div id="info"></div><canvas id="scene" aria-label="Vista 3D della deformata"></canvas>
<p class="note">Il riferimento grigio mostra la geometria originale. La scala modifica solo la visualizzazione; gli spostamenti numerici restano quelli dell'analisi salvata.</p></main>
<script id="deformation-data" type="application/json">__DATA__</script><script>
"use strict";
const data=JSON.parse(document.getElementById('deformation-data').textContent);
const canvas=document.getElementById('scene'), ctx=canvas.getContext('2d');
const slider=document.getElementById('slider'), factor=document.getElementById('factor'), reference=document.getElementById('reference');
let scale=data.scale,yaw=-0.8,pitch=0.55,zoom=1,drag=null;
const maximum=data.segments.reduce((v,s)=>s.u.reduce((m,u)=>Math.max(m,Math.hypot(...u)),v),0);
const original=data.segments.flatMap(s=>s.p);
function bounds(points){let lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];for(const p of points)for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],p[i]);hi[i]=Math.max(hi[i],p[i]);}return {center:lo.map((v,i)=>(v+hi[i])/2),span:Math.max(...hi.map((v,i)=>v-lo[i])),lo,hi};}
function draw(){
 const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
 canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
 const moved=data.segments.map(s=>s.p.map((p,j)=>p.map((v,i)=>v+scale*s.u[j][i])));
 const points=original.concat(moved.flat()),box=bounds(points);
 function rotate(p){const x=p[0]-box.center[0],y=p[1]-box.center[1],z=p[2]-box.center[2];const u=Math.cos(yaw)*x-Math.sin(yaw)*y;const v=Math.sin(yaw)*x+Math.cos(yaw)*y;return [u,Math.cos(pitch)*z-Math.sin(pitch)*v,Math.sin(pitch)*z+Math.cos(pitch)*v];}
 const fit=bounds(points.map(rotate));const unit=0.88*Math.min(w/Math.max(fit.hi[0]-fit.lo[0],1e-12),h/Math.max(fit.hi[1]-fit.lo[1],1e-12))*zoom;
 function project(p){const r=rotate(p);return [w/2+unit*(r[0]-fit.center[0]),h/2-unit*(r[1]-fit.center[1]),r[2]];}
 function line(points,color,width,dashed){const a=project(points[0]),b=project(points[1]);ctx.beginPath();ctx.setLineDash(dashed?[4,4]:[]);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}
 if(reference.checked)for(const s of data.segments)line(s.p,'#bac5ce',0.8,true);
 const order=data.segments.map((s,i)=>({s,i,depth:moved[i].reduce((v,p)=>v+project(p)[2],0)/2})).sort((a,b)=>a.depth-b.depth);
 for(const item of order)line(moved[item.i],item.s.color,Math.max(1,item.s.width),false);
 document.getElementById('info').textContent=`Scala: ${scale.toPrecision(4)}x | max |u| reale: ${maximum.toPrecision(5)} | max |u| visualizzato: ${(maximum*scale).toPrecision(5)} (unità del modello)`;
}
function setScale(value){if(!Number.isFinite(value)||value<0)return;scale=value;slider.max=Math.max(10,4*data.auto,scale);slider.value=scale;factor.value=Number(scale.toPrecision(8));draw();}
slider.addEventListener('input',()=>setScale(Number(slider.value)));factor.addEventListener('change',()=>setScale(Number(factor.value)));
document.getElementById('auto').onclick=()=>setScale(data.auto);document.getElementById('real').onclick=()=>setScale(1);document.getElementById('zero').onclick=()=>setScale(0);
document.getElementById('reset').onclick=()=>{yaw=-0.8;pitch=0.55;zoom=1;draw();};reference.onchange=draw;
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};
canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*0.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-drag[1])*0.008));drag=[e.clientX,e.clientY];draw();};
canvas.onpointerup=()=>{drag=null;};canvas.onpointercancel=()=>{drag=null;};
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(0.1,Math.min(10,zoom*Math.exp(-e.deltaY*0.001)));draw();},{passive:false});
new ResizeObserver(draw).observe(canvas);setScale(scale);
</script></body></html>'''
    page = page.replace("__TITLE__", html.escape(title)).replace("__DATA__", data)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    return str(target)
