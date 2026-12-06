import re
t=open('template.html',encoding='utf8').read()
# nav replaces old top bar
m=re.search(r'<div class="top"><div class="brand">.*?</div></div>\n(?=<div class="hero">)',t,re.S); assert m
nav='''<div class="nvw"><div class="brand">🎓 Curriculum<span>IQ</span></div><nav class="nv"><a href="#/analyze">Analyse</a><a href="#/explore">Explorer</a><a href="#/compare">Compare</a><a href="#/insights">Insights</a><a href="#/annotate">Annotate</a><a href="#/model">Model</a><a href="#/about">About</a></nav><div><button class="ib" id="hb">🕘</button><button class="ib" id="tg" title="Toggle dark mode">🌙</button></div></div>
<section id="p-analyze" class="pg">
'''
t=t.replace(m.group(0),nav)
a='<div id="out"></div><div class="foot" id="foot"></div></div>'; assert a in t
t=t.replace(a,'<div id="out"></div></section>\n'+"".join(f'<section id="p-{k}" class="pg hidden"></section>\n' for k in ["explore","compare","insights","annotate","model","about"])+'<div id="dm" class="dm"></div><div class="foot" id="foot"></div></div>')
t=t.replace('<script>\nconst DATA=','<script>\nconst DATA=') 
css='''.nvw{display:flex;align-items:center;gap:14px;position:sticky;top:0;z-index:15;background:var(--bg);padding:10px 0;margin-bottom:12px;border-bottom:1px solid var(--line)}
.nv{display:flex;gap:4px;flex:1;overflow-x:auto}.nv a{padding:8px 14px;border-radius:12px;font-weight:600;font-size:14px;color:var(--ink);text-decoration:none;white-space:nowrap}.nv a:hover{background:var(--tab)}.nv a.on{background:var(--ind);color:#fff}[data-theme=dark] .nv a.on{background:var(--vio)}
.pt{font-size:26px;font-weight:800;margin-bottom:4px}.gr{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}.cc{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px;cursor:pointer;transition:.15s}.cc:hover{transform:translateY(-3px);box-shadow:0 10px 24px rgba(79,70,229,.18)}
.dm{position:fixed;inset:0;background:rgba(10,8,36,.55);z-index:25;display:none;justify-content:flex-end}.dm.open{display:flex}.mc{background:var(--card);width:min(480px,100%);height:100%;overflow:auto;padding:22px}
.row2{display:flex;gap:12px}@media(max-width:700px){.row2{flex-direction:column}}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin:14px 0}.fs{background:linear-gradient(135deg,#4F46E5,#7C3AED);color:#fff;border-radius:12px;padding:10px 12px}.fs small{color:#E9E5FF}
.ck{list-style:none;font-size:14px}.ck li{margin:7px 0;padding-left:20px;position:relative}.ck li:before{content:"✓";position:absolute;left:0;color:#10B981;font-weight:800}details{margin:6px 0}summary{cursor:pointer}
code{background:var(--tab);padding:1px 6px;border-radius:6px;font-size:13px}.top{display:flex}
'''
t=t.replace('</style>',css+'</style>',1)
core_end='$("#file").onchange=e=>rd(e.target.files[0]);'
js=open('pages.js',encoding='utf8').read()
assert core_end in t
t=t.replace('</script></body></html>',js+'\n</script></body></html>')
# old brand style class .top reused by match cards: keep flex. 
open('template.html','w',encoding='utf8').write(t); print('ok')
