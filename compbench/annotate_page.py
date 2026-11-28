"""Self-contained HTML annotation page (no server, no dependencies).

Open the generated file in a browser from inside the project folder. Labels are saved in the
browser's localStorage as you go and exported with the "Export CSV" button; put the CSV in
human/labels/. Keys: 1/2/3 choose, arrows move, n = note.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
 :root{--bg:#f6f6f4;--fg:#1d1d1b;--mut:#6b6b66;--acc:#1f4e79;--card:#fff;--line:#ddd}
 @media(prefers-color-scheme:dark){:root{--bg:#171716;--fg:#ececea;--mut:#a3a39e;--acc:#7fb2e5;--card:#222220;--line:#3a3a37}}
 body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
 header{display:flex;gap:1rem;align-items:center;padding:.6rem 1rem;border-bottom:1px solid var(--line);flex-wrap:wrap}
 header h1{font-size:1rem;margin:0}
 #prog{color:var(--mut)} main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:1rem;padding:1rem}
 @media(max-width:900px){main{grid-template-columns:1fr}}
 .stage{position:relative;background:var(--card);border:1px solid var(--line);display:flex;justify-content:center;align-items:center;min-height:300px}
 .stage img{max-width:100%;max-height:78vh;display:block}
 .stage svg{position:absolute;inset:0;pointer-events:none}
 aside{background:var(--card);border:1px solid var(--line);padding:1rem;border-radius:6px}
 .prompt{font-size:1.15rem;font-weight:600;margin:.2rem 0 1rem}
 .info{font-size:.85rem;color:var(--mut);white-space:pre-wrap;margin-bottom:1rem}
 .choices button{display:block;width:100%;margin:.35rem 0;padding:.6rem;border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:5px;cursor:pointer;text-align:left;font-size:.95rem}
 .choices button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
 textarea{width:100%;box-sizing:border-box;min-height:3.5rem;background:transparent;color:var(--fg);border:1px solid var(--line);border-radius:5px}
 nav{display:flex;gap:.5rem;margin-top:.8rem} nav button,header button,header input{padding:.4rem .7rem;border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:5px}
 .guide{font-size:.8rem;color:var(--mut);margin-top:1rem}
</style></head><body>
<header><h1>__TITLE__</h1><label>Annotator <input id="who" size="8" placeholder="initials"></label>
<span id="prog"></span><button id="jump">Next unlabelled</button><button id="exp">Export CSV</button></header>
<main><div class="stage"><img id="img" alt=""><svg id="ov"></svg></div>
<aside><div class="prompt" id="prompt"></div><div class="info" id="info"></div>
<div class="choices" id="choices"></div><label>Note (n)<textarea id="note"></textarea></label>
<nav><button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button></nav>
<div class="guide">__GUIDE__</div></aside></main>
<script>
const ITEMS=__ITEMS__, CHOICES=__CHOICES__, KEY="__KEY__";
let who=localStorage.getItem(KEY+":who")||""; const W=document.getElementById("who"); W.value=who;
W.onchange=()=>{who=W.value.trim();localStorage.setItem(KEY+":who",who);load();show()};
let labels={}, i=0;
function sk(){return KEY+":labels:"+who}
function load(){labels=JSON.parse(localStorage.getItem(sk())||"{}")}
function save(){localStorage.setItem(sk(),JSON.stringify(labels))}
function show(){const it=ITEMS[i];const img=document.getElementById("img");img.src=it.src;
 document.getElementById("prompt").textContent=it.prompt;document.getElementById("info").innerHTML=it.info||"";
 const L=labels[it.id]||{};const c=document.getElementById("choices");c.innerHTML="";
 CHOICES.forEach((ch,k)=>{const b=document.createElement("button");b.textContent=(k+1)+"  "+ch;
  if(L.label===ch)b.className="on";b.onclick=()=>{set(ch)};c.appendChild(b)});
 document.getElementById("note").value=L.note||"";
 const n=Object.keys(labels).filter(k=>labels[k].label).length;
 document.getElementById("prog").textContent=`item ${i+1}/${ITEMS.length} · labelled ${n}`+(who?"":" · enter initials first");
 img.onload=()=>draw(it,img)}
function draw(it,img){const s=document.getElementById("ov");s.innerHTML="";if(!it.boxes)return;
 const r=img.getBoundingClientRect(),p=s.getBoundingClientRect();
 s.setAttribute("viewBox",`0 0 ${p.width} ${p.height}`);const sx=r.width/it.w,sy=r.height/it.h,ox=r.left-p.left,oy=r.top-p.top;
 it.boxes.forEach(b=>{const e=document.createElementNS("http://www.w3.org/2000/svg","rect");
  e.setAttribute("x",ox+b.box[0]*sx);e.setAttribute("y",oy+b.box[1]*sy);e.setAttribute("width",(b.box[2]-b.box[0])*sx);
  e.setAttribute("height",(b.box[3]-b.box[1])*sy);e.setAttribute("fill","none");e.setAttribute("stroke",b.color);
  e.setAttribute("stroke-width",2);e.setAttribute("stroke-dasharray",b.confident?"":"5 4");s.appendChild(e);
  const t=document.createElementNS("http://www.w3.org/2000/svg","text");t.setAttribute("x",ox+b.box[0]*sx+3);
  t.setAttribute("y",oy+b.box[1]*sy+14);t.setAttribute("fill",b.color);t.setAttribute("font-size","12");
  t.textContent=b.label;s.appendChild(t)})}
function set(ch){if(!who){alert("Enter your initials first");return}const id=ITEMS[i].id;
 labels[id]=Object.assign(labels[id]||{},{label:ch,t:new Date().toISOString()});save();if(i<ITEMS.length-1)i++;show()}
document.getElementById("note").oninput=e=>{const id=ITEMS[i].id;labels[id]=Object.assign(labels[id]||{},{note:e.target.value});save()};
document.getElementById("prev").onclick=()=>{if(i>0)i--;show()};document.getElementById("next").onclick=()=>{if(i<ITEMS.length-1)i++;show()};
document.getElementById("jump").onclick=()=>{const k=ITEMS.findIndex(it=>!(labels[it.id]||{}).label);if(k>=0){i=k;show()}};
document.getElementById("exp").onclick=()=>{const q=v=>'"'+String(v??"").replace(/"/g,'""')+'"';
 const rows=[["uid","label","note","annotator","time"]].concat(ITEMS.map(it=>{const L=labels[it.id]||{};return[it.id,L.label,L.note,who,L.t]}));
 const blob=new Blob([rows.map(r=>r.map(q).join(",")).join("\n")],{type:"text/csv"});
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=KEY+"_"+(who||"anon")+".csv";a.click()};
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA"||e.target.tagName==="INPUT")return;
 const k=parseInt(e.key);if(k>=1&&k<=CHOICES.length)set(CHOICES[k-1]);
 if(e.key==="ArrowRight")document.getElementById("next").click();if(e.key==="ArrowLeft")document.getElementById("prev").click();
 if(e.key==="n"){e.preventDefault();document.getElementById("note").focus()}});
window.onresize=()=>draw(ITEMS[i],document.getElementById("img"));
load();show();
</script></body></html>
"""


def write_page(path: Path, title: str, key: str, items: list[dict], choices: list[str], guide: str) -> None:
    """items: {id, src (relative to the page), prompt, info?, boxes?, w?, h?}"""
    page = (TEMPLATE.replace("__TITLE__", html.escape(title))
            .replace("__KEY__", key)
            .replace("__GUIDE__", guide)
            .replace("__ITEMS__", json.dumps(items))
            .replace("__CHOICES__", json.dumps(choices)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
