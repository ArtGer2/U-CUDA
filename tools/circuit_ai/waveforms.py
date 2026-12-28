"""Self-contained waveform viewer. Reported errors always use the full series."""

import html
import itertools
import json

import numpy as np

from arithmetic import Model
from cases import read
from evaluate import (
    measurements,
    normal_trace,
    raw_trace,
    reference_arrays,
    validation_grid,
)


def indices(t, arrays):
    # Keep extrema of each curve and the largest discrepancy within each display bucket.
    n = len(t)
    if n <= 2400:
        return np.arange(n)
    out = [0, n - 1]
    for start, stop, buckets in ((0, n, 450), (0, n // 20, 140), (n - n // 20, n, 140)):
        edges = np.linspace(start, stop, buckets + 1, dtype=int)
        for l, r in itertools.pairwise(edges):
            if r <= l:
                continue
            block = arrays[l:r]
            out.extend((l + np.argmin(block, axis=0)).tolist())
            out.extend((l + np.argmax(block, axis=0)).tolist())
            out.append(l + int(np.argmax(np.abs(block[:, -1] - block[:, 0]))))
    return np.unique(out)


def plot(d):
    result = read(d / "result.json")
    c = read(d / "case.json")
    base = read(d / "base.json")
    t, ng, ref, fine = reference_arrays(d)
    if c["noise"]:
        draw_signals(d, c, {"ngspice · случайная реализация": ng}, t, report=True)
        return
    coverage = result.get("error", {}).get("coverage")
    if not coverage:
        coverage = base.get("native", {}).get("error", {}).get("coverage")
    dense = fine and bool(coverage)
    if dense:
        t, ref = validation_grid(d, c, coverage["substeps"])
        ng = normal_trace(d, c, t)
    elif c["h"] and "error" not in result and "native" not in base:
        # A rejected incomplete solver run still has a useful adaptive reference.
        with np.load(d / ("fine.npz" if fine else "ng.npz"), allow_pickle=False) as data:
            if "raw_t" in data:
                if fine:
                    t, ref = raw_trace(d, "fine", c)
                    ng = normal_trace(d, c, t)
                else:
                    t, ng = raw_trace(d, "ng", c)
    curves = {"ngspice · уточнённый": ref} if fine else {}
    curves["ngspice"] = ng
    if "native" in base and not (dense and base["native"].get("delegated")):
        u, _ = measurements(d, c, "native", t, interpolate=dense)
        curves[base["native"]["engine"]] = u
    channels = None
    label = ""
    if result.get("selection", {}).get("chosen") == "events":
        from events import solve

        label = "Событийная модель CPU"
        curves[label] = solve(read(d / "events.json"), c, t)
        channels = result["error"]["channels"]
    elif "error" in result:
        m = Model(read(d / f"answer-{result['attempt']}.json")["answer"], c, None)
        ai, _ = measurements(d, c, "candidate", t, m, interpolate=dense)
        choice = result.get("selection", {}).get("chosen")
        label = "Сокращение ДАУ" if choice in ("original", "sparse", "ngspice", "native") else "ИИ"
        if choice == "equilibrium":
            label = "Нулевое равновесие"
        if result["status"] != "verified":
            label += " · не принято"
        curves[label] = ai
        channels = result["error"]["channels"]
    elif "native" in base and not base["native"]["delegated"]:
        label = "U-CUDA"
        channels = base["native"]["error"]["channels"]
    draw_signals(d, c, curves, t, channels, report=True, label=label)


def draw_signals(d, c, curves, t, channels=None, report=False, label=""):
    data = []
    for i, channel in enumerate(channels or [{"node": name, "rmse_V": None} for name in c["nodes"]]):
        a = np.stack([x[:, i] for x in curves.values()], axis=1)
        if not c["h"]:
            a = abs(a)
        ix = indices(t, a)
        data.append(
            {
                "name": channel["node"],
                "err": channel["rmse_V"],
                "points": np.column_stack([ix, t[ix], a[ix]]).tolist(),
            }
        )
    payload = json.dumps(
        {"data": data, "labels": list(curves), "n": len(t), "ac": not c["h"]},
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    page = PAGE.replace("@@TITLE@@", html.escape(d.name)).replace("@@DATA@@", payload)
    if not report:
        page = page.replace('<a href="../Report.html">← Все схемы</a>', "")
    if label:
        page = page.replace("RMSE по выходу", "RMSE (" + label + ") по выходу")
    if channels is None:
        page = page.replace("Для RMSE используются все отсчёты. ", "")
    (d / "signals.html").write_text(page, encoding="utf8")


PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@TITLE@@ · Сравнение выходов</title><style>
body{font:16px/1.5 "Segoe UI",sans-serif;color:#142e38;background:#f2f6f7;margin:0}main{max-width:1320px;margin:auto;padding:3vw}
h1{font-size:clamp(23px,3vw,38px);margin:12px 0}a{color:#17695e}select,label,button{padding:7px 10px;font:inherit;border:1px solid #bfcecf;border-radius:7px;background:white}
section{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:16px}#legend label{cursor:pointer;font-weight:600}
canvas{width:100%;height:min(51vh,540px);min-height:290px;display:block;background:white;border-radius:12px}
p{max-width:1100px}#info{margin-top:10px;font-variant-numeric:tabular-nums;min-height:32px}#score{font-weight:600;color:#145b55}
</style><main><a href="../Report.html">← Все схемы</a><h1>@@TITLE@@</h1>
<section>Выход <select id="node" aria-label="Выход"></select>
<select id="interval" aria-label="Интервал"><option>Весь интервал</option><option>Первые 5%</option><option>Последние 5%</option></select>
<select id="kind" aria-label="Величина"><option>Напряжение</option><option>Разность с опорой</option></select><span id="score"></span></section>
<section id="legend"></section><canvas id="chart" aria-label="Сравнение выходов"></canvas><div id="info"></div>
<p id="note"></p><p>График показывает выборку с сохранением экстремумов. При наведении видны значения в ближайшей показанной точке. Для RMSE используются все отсчёты. Можно отключать отдельные линии.</p></main>
<script>
const s=@@DATA@@, el=k=>document.getElementById(k), c=el('chart'), ctx=c.getContext('2d'),
palette=['#192e48','#a2750e','#596ed6','#00886d'],shown=s.labels.map(()=>true);
const fmt=x=>x===0?'0':Number(x.toPrecision(5)).toString().replace('.',',');
const node=el('node'),rng=el('interval'),kind=el('kind');
for(const d of s.data)node.add(new Option('V('+d.name+')'));
kind.disabled=s.labels.length===1;
node.selectedIndex=s.data[0].err===null?0:s.data.findIndex(d=>d.err===Math.max(...s.data.map(a=>a.err)));
if(s.ac)kind.options[0].text='Модуль напряжения';
el('note').textContent=(kind.disabled?'Расчёт · ':'Опора — ')+s.labels[0]+'. Отсчётов на выходе — '+s.n+'. '+(s.ac?'Показан модуль сигнала и разность модулей. Для ошибки в отчёте учитывается также фаза.':'');
s.labels.forEach((v,i)=>{const a=document.createElement('label'),b=document.createElement('input');b.type='checkbox';b.checked=true;
b.onchange=()=>{shown[i]=b.checked;draw()};a.append(b,document.createTextNode(v));a.style.color=palette[i];el('legend').append(a)});
function draw(mx){
const w=c.clientWidth,h=c.clientHeight,k=window.devicePixelRatio||1;c.width=w*k;c.height=h*k;ctx.scale(k,k);
const data=s.data[node.selectedIndex], diff=kind.selectedIndex, end=Math.max(1,Math.floor(s.n/20));
const points=data.points.filter(r=>rng.selectedIndex===0||(rng.selectedIndex===1?r[0]<end:r[0]>=s.n-end));
el('score').textContent=data.err===null?'':'RMSE по выходу за весь интервал  '+fmt(data.err)+' В';el('info').textContent='';
let low=Infinity,hi=-Infinity;
function y(r,j){return r[j+2]-(diff?r[2]:0)}
for(const p of points)for(let i=0;i<shown.length;i++)if(shown[i]){low=Math.min(low,y(p,i));hi=Math.max(hi,y(p,i))}
if(!Number.isFinite(low))return;
const dy=(hi-low)*.08||Math.max(1e-8,Math.abs(hi)*.08);low-=dy;hi+=dy;
const x0=points[0][1],xn=points.at(-1)[1],xf=u=>s.ac?Math.log(u):u;
const X=x=>85+(xf(x)-xf(x0))/(xf(xn)-xf(x0)||1)*(w-125),Y=y=>h-45-(h-68)*(y-low)/(hi-low);
ctx.font='12px Segoe UI';ctx.fillStyle='#496371';ctx.lineWidth=1;ctx.strokeStyle='#e2e8eb';
for(let j=0;j<=5;j++){let v=low+j*(hi-low)/5;ctx.beginPath();ctx.moveTo(85,Y(v));ctx.lineTo(w-40,Y(v));ctx.stroke();ctx.fillText(fmt(v),7,Y(v)+4)}
ctx.fillText('В',7,14);const ticks=w<650?2:5;
for(let j=0;j<=ticks;j++){let u=j/ticks,v=s.ac?x0*Math.pow(xn/x0,u):x0+(xn-x0)*u;ctx.fillText(fmt(v),X(v)-16,h-23)}
ctx.fillText(s.ac?'Частота, Гц':'Время, с',w/2-25,h-5);
s.labels.forEach((v,i)=>{if(!shown[i])return;ctx.beginPath();ctx.strokeStyle=palette[i];ctx.lineWidth=i===0?2.8:1.55;
ctx.setLineDash(i===shown.length-1?[6,3]:[]);for(const r of points)ctx.lineTo(X(r[1]),Y(y(r,i)));ctx.stroke()});
ctx.setLineDash([]);if(typeof mx!=='number')return;
const p=points.reduce((best,a)=>Math.abs(X(a[1])-mx)<Math.abs(X(best[1])-mx)?a:best);
ctx.beginPath();ctx.lineWidth=1;ctx.strokeStyle='#657f86';ctx.moveTo(X(p[1]),20);ctx.lineTo(X(p[1]),h-45);ctx.stroke();
el('info').textContent=[fmt(p[1])+(s.ac?' Гц':' с'),...s.labels.map((v,i)=>shown[i]?v+'  '+fmt(y(p,i))+' В':'').filter(Boolean)].join('   ·   ');
}
node.onchange=rng.onchange=kind.onchange=window.onresize=()=>draw();c.onpointermove=e=>draw(e.offsetX);c.onpointerleave=()=>draw();draw();
</script></html>"""
