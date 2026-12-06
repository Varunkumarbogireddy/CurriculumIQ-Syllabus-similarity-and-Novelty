t=open('template.html',encoding='utf8').read()
def rep(a,b,all_=False):
    global t
    assert a in t,a[:60]; t=t.replace(a,b) if all_ else t.replace(a,b,1)
rep(":root{--ink:#1E1B4B;--ind:#4338CA;--vio:#7C3AED;--lil:#C4B5FD;--bg:#F8F7FF;--line:#E9E5FF;--mut:#6B7280;--amb:#F59E0B}",
 ":root{--ink:#1E1B4B;--ind:#4338CA;--acc:#4338CA;--vio:#7C3AED;--lil:#C4B5FD;--bg:#F8F7FF;--line:#E9E5FF;--mut:#6B7280;--amb:#F59E0B;--card:#fff;--tab:#EDE9FE}\n[data-theme=dark]{--ink:#EDE9FE;--acc:#A78BFA;--bg:#0B0824;--line:#2E2A6B;--mut:#A5A3C9;--card:#16113F;--tab:#241E5C}")
rep("body{font-family","body{transition:background .3s,color .3s;font-family")
rep(".card{background:#fff;",".card{background:var(--card);"); rep(".match{background:#fff;",".match{background:var(--card);")
rep("background:#fff}textarea","background:var(--card);color:var(--ink)}textarea")
rep(".tab{border:0;background:#EDE9FE;",".tab{border:0;background:var(--tab);"); rep(".btn.g{background:#EDE9FE;",".btn.g{background:var(--tab);")
rep(".bar{height:9px;background:#EDE9FE;",".bar{height:9px;background:var(--tab);"); rep("font-weight:600;background:#F5F3FF}","font-weight:600;background:var(--tab);color:var(--ink)}")
rep("background:#F3F4F6;border-radius:8px","background:var(--tab);border-radius:8px"); rep('style="background:#F5F3FF"','style="background:var(--tab)"')
rep(".unit{border-radius:12px;",".unit{color:#1E1B4B;border-radius:12px;"); rep("color:var(--ind)","color:var(--acc)",True)
rep(".tab.on{background:var(--ind);color:#fff}",".tab.on{background:var(--ind);color:#fff}[data-theme=dark] .tab.on{background:var(--vio)}")
rep("</style>","""
.top{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}.brand{font-weight:800;font-size:18px}.brand span{color:var(--acc)}
.ib{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:12px;padding:8px 14px;font-weight:600;cursor:pointer;font-size:14px;margin-left:8px}
#hist{position:fixed;top:0;right:0;height:100%;width:min(360px,92vw);background:var(--card);border-left:1px solid var(--line);box-shadow:-10px 0 40px rgba(0,0,0,.2);transform:translateX(105%);transition:transform .3s;z-index:20;padding:20px;overflow:auto}#hist.open{transform:none}
.hi{border:1px solid var(--line);border-radius:14px;padding:12px;margin:10px 0;cursor:pointer}.hi:hover{border-color:var(--vio)}
.drop{border:2px dashed var(--lil);border-radius:16px;padding:34px;text-align:center;cursor:pointer;transition:.2s}.drop.over,.drop:hover{background:var(--tab);border-color:var(--vio)}
.flt{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px}.flt input{flex:1;min-width:180px;border:1px solid var(--line);border-radius:12px;padding:9px 12px;background:var(--card);color:var(--ink);font:inherit}.flt select{width:auto}
.chipb{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:99px;padding:7px 14px;font-weight:600;cursor:pointer;font-size:13px}.chipb.on{background:var(--vio);color:#fff;border-color:var(--vio)}
.pb{display:flex;height:8px;border-radius:99px;overflow:hidden;margin-top:6px}.pb i{display:block;height:100%}.lg{font-size:11px;color:var(--mut);margin-top:3px}
.act{display:flex;gap:12px;align-items:flex-start;border:1px solid var(--line);border-radius:14px;padding:12px 14px;margin-bottom:10px}.act .n{min-width:34px;height:34px;border-radius:10px;display:flex;align-items:center;justify-content:center;font-weight:800;color:#fff}
.gp{transition:stroke-dasharray 1.1s cubic-bezier(.2,.8,.2,1)}
@keyframes up{from{opacity:0;transform:translateY(10px)}}#out>*{animation:up .5s ease both}#out>*:nth-child(2){animation-delay:.07s}#out>*:nth-child(3){animation-delay:.14s}
.toast{position:fixed;bottom:22px;left:50%;transform:translateX(-50%);background:#1E1B4B;color:#fff;padding:10px 20px;border-radius:12px;font-size:14px;z-index:30}
</style>""")
rep('<div class="hero">','<div class="top"><div class="brand">🎓 Curriculum<span>IQ</span></div><div><button class="ib" id="hb">🕘 History</button><button class="ib" id="tg" title="Toggle dark mode">🌙</button></div></div>\n<div class="hero">')
rep('<div class="card"><div class="tabs" id="mode">','<div id="hist"><h3>Recent analyses</h3><div id="hl"></div><button class="ib" id="hc" style="margin:0">Clear</button> <button class="ib" id="hx" style="margin:0">Close</button></div>\n<div class="card"><div class="tabs" id="mode">')
rep('<input type="file" id="file" accept=".txt,text/plain"><small>','<div class="drop" id="dz"><div style="font-size:30px">📥</div><b>Drop a .txt syllabus here</b><br><small>or click to browse</small></div><input type="file" id="file" accept=".txt,text/plain" class="hidden"><small>')
rep('<button class="btn" id="go">Analyse syllabus</button>','<button class="btn" id="go">Analyse syllabus</button> <small>(Ctrl + Enter)</small>')
rep('["Overview","Matches","Compare","Explain"].map((t,i)=>`<button class="tab ${i?"":"on"}" data-t="${i}">${["📊","🔎","🧩","🧠"][i]} ${t}</button>`)','["Overview","Matches","Compare","Explain","Next steps"].map((t,i)=>`<button class="tab ${i?"":"on"}" data-t="${i}">${["📊","🔎","🧩","🧠","✅"][i]} ${t}</button>`)')
rep("const tabs=[overview,matches,compare,explain];","const tabs=[overview,matches,compare,explain,actions];")
rep('$("#rb").innerHTML=tabs[i]();if(i==2)wire()};','$("#rb").innerHTML=tabs[i]();if(i==2)wire();if(i==1)wireM();const g=$("#gp");if(g)setTimeout(()=>g.setAttribute("stroke-dasharray",g.dataset.d+" 251.3"),40)};')
rep('stroke-dasharray="${L*v} ${L}"','stroke-dasharray="0 ${L}" id="gp" class="gp" data-d="${L*v}"')
rep('<div class="card" id="rb"></div>`;$("#out").innerHTML=h;','<div class="card" id="rb"></div><button class="ib" id="cp" style="margin:14px 0 0">📋 Copy summary</button>`;$("#out").innerHTML=h;document.querySelectorAll(".kpi .v").forEach(cu);$("#cp").onclick=copySum;')
a=t.index("function matches(){"); b=t.index("function compare(){")
t=t[:a]+open('new_fns.js',encoding='utf8').read()+t[b:]
rep('<br><small>0% = duplicate · 100% = entirely new</small></div>','<br><small>0% = duplicate · 100% = entirely new</small>${deptBars()}</div>')
rep("function band(n){",open('dept.js',encoding='utf8').read()+"function band(n){")
rep('$("#file").onchange=e=>{const f=e.target.files[0];if(f)f.text().then(t=>{$("#txt").value=t})};',open('helpers.js',encoding='utf8').read()+'$("#file").onchange=e=>rd(e.target.files[0]);')
rep('CUR=c;R=Core.analyze(c,ex);render();','CUR=c;R=Core.analyze(c,ex);render();saveH({title:c.title,nov:R.nov,top:R.rows[0].o.id,sim:R.rows[0].sim,ex:mode==="sample"?ex:null,text:mode==="sample"?null:$("#txt").value.slice(0,20000),time:Date.now()});')
open('template.html','w',encoding='utf8').write(t)
print("patched")
