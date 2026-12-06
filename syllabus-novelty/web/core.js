(function(root){
const Core={};let D,IDF,STOP,FE;const CACHE=new Map();
const SUF=["ations","ation","ings","ing","ies","ness","ment","ers","ed","es","s"];
const lemma=t=>{for(const s of SUF)if(t.endsWith(s)&&t.length-s.length>=4)return t.slice(0,-s.length);return t};
const tok=t=>((t||"").replace(/\s+/g," ").toLowerCase().match(/[a-z][a-z0-9+#]{1,}/g)||[]).filter(x=>!STOP.has(x)).map(lemma);
const HEADS=[["prerequisites","pre-?requisites?"],["outcomes","(?:learning|course)\\s*outcomes?|outcomes?"],["objectives","(?:course\\s*)?objectives?|aims?"],["textbooks","text\\s*books?|references?|reading\\s*list"],["assessment","assessment|evaluation|grading"],["code","course\\s*code|code"],["title","course\\s*title|title"],["units","syllabus|units?|course\\s*contents?|contents?"]].map(([k,p])=>[k,new RegExp("^\\s*(?:"+p+")\\s*:?\\s*(.*)$","i")]);
const UNIT=/^\s*(?:unit|module)\s*[\w.]+\s*[:.\-\u2013]\s*(.*)$/i;
function parse(text){const secs={};let cur=null;
 for(const line of text.split(/\r?\n/)){if(!line.trim())continue;let ok=false;
  if(line.length<300&&!UNIT.test(line))for(const[k,rx]of HEADS){const m=rx.exec(line);if(m&&line.split(":")[0].length<=40){cur=k;secs[k]=secs[k]||[];if(m[1].trim())secs[k].push(m[1].trim());ok=true;break}}
  if(!ok){const k=cur||"preamble";(secs[k]=secs[k]||[]).push(line.trim())}}
 const S={};for(const k in secs)S[k]=secs[k].join(" ");
 let units=[],buf=null;for(const line of secs.units||[]){const m=UNIT.exec(line);if(m){if(buf)units.push(buf);buf=[m[1].trim(),""]}else if(buf)buf[1]+=" "+line;else buf=[line,""]}
 if(buf)units.push(buf);units=units.map(([t,d])=>[t.trim(),d.replace(/\s+/g," ").trim()]).filter(([t,d])=>(t+d).trim());
 if(!units.length&&S.units)units=[[S.units.slice(0,80),S.units]];
 const title=S.title||(text.trim().split(/\r?\n/)[0]||"").slice(0,100);
 const doc=Object.keys(S).filter(k=>k!=="code"&&k!=="assessment").map(k=>S[k]).join(" ")+" "+title;
 return{id:"UPLOADED",title,dept:"UPLOAD",doc,obj:S.objectives||"",out:S.outcomes||"",uni:S.units||"",books:S.textbooks||"",pre:S.prerequisites||"",units}}
function vec(tokens){const tf=new Map();for(const t of tokens)tf.set(t,(tf.get(t)||0)+1);const v=new Map();let n=0;
 for(const[t,c]of tf)if(IDF.has(t)){const w=(1+Math.log(c))*IDF.get(t);v.set(t,w);n+=w*w}n=Math.sqrt(n);if(n)for(const[t,w]of v)v.set(t,w/n);return v}
function cos(a,b){if(a.size>b.size)[a,b]=[b,a];let s=0;for(const[t,w]of a){const x=b.get(t);if(x)s+=w*x}return s}
const jac=(a,b)=>{if(!a.size&&!b.size)return 0;let i=0;for(const x of a)if(b.has(x))i++;return i/(a.size+b.size-i)};
function rep(c){if(c.id!=="UPLOADED"&&CACHE.has(c.id))return CACHE.get(c.id);const dt=tok(c.doc),dv=vec(dt);
 const top=new Set([...dv].sort((x,y)=>y[1]-x[1]||(x[0]<y[0]?-1:1)).slice(0,20).map(x=>x[0]));
 const r={c,dv,obj:vec(tok(c.obj)),out:vec(tok(c.out)),uni:vec(tok(c.uni)),units:c.units.map(([t,d])=>vec(tok(t+". "+d))),
  ukw:new Set(c.units.flatMap(([t])=>tok(t))),top,books:new Set(tok(c.books)),pre:new Set(tok(c.pre)),n:dt.length};
 if(c.id!=="UPLOADED")CACHE.set(c.id,r);return r}
function sim(A,B){return A.units.map(a=>B.units.map(b=>cos(a,b)))}
const mean=a=>a.reduce((x,y)=>x+y,0)/(a.length||1);
function feats(A,B,S){S=S||sim(A,B);const rm=S.map(r=>Math.max(...r)),cm=S[0].map((_,j)=>Math.max(...S.map(r=>r[j])));
 const flat=S.flat().sort((x,y)=>y-x),k=Math.min(3,flat.length),T=D.tau;
 return[cos(A.dv,B.dv),.5*(mean(rm)+mean(cm)),mean(flat.slice(0,k)),.5*(mean(rm.map(x=>+(x>=T)))+mean(cm.map(x=>+(x>=T)))),cos(A.obj,B.obj),cos(A.out,B.out),cos(A.uni,B.uni),jac(A.ukw,B.ukw),jac(A.top,B.top),jac(A.books,B.books),jac(A.pre,B.pre),Math.min(A.n,B.n)/Math.max(A.n,B.n,1)]}
function predict(f){const M=D.model,z=f.map((x,i)=>(x-M.mean[i])/M.scale[i]);
 const lg=M.coef.map((w,k)=>w.reduce((s,x,i)=>s+x*z[i],M.icpt[k]));const mx=Math.max(...lg),e=lg.map(x=>Math.exp(x-mx)),s=e.reduce((a,b)=>a+b,0),p=e.map(x=>x/s);
 const sim_=Math.min(1,Math.max(0,M.rcoef.reduce((s,x,i)=>s+x*z[i],M.ricpt)));const ci=p.indexOf(Math.max(...p));
 return{p,cls:M.classes[ci],sim:sim_,z}}
function wtopk(v,k=3){const s=[...v].sort((a,b)=>b-a).slice(0,k),w=s.map((_,i)=>s.length-i);return s.reduce((a,x,i)=>a+x*w[i],0)/w.reduce((a,b)=>a+b,0)}
function analyze(c,excl){const A=rep(c),rows=[];
 for(const o of D.courses){if(o.id===excl)continue;const B=rep(o),S=sim(A,B),f=feats(A,B,S),r=predict(f);rows.push({o,f,S,...r})}
 rows.sort((a,b)=>b.sim-a.sim);
 const best=A.units.map((u,i)=>Math.max(...rows.map(r=>Math.max(...r.S[i])))),cov=mean(best.map(x=>+(x>=D.tau)));
 const nov=1-(D.nw*wtopk(rows.map(r=>r.sim))+(1-D.nw)*cov);
 const hi=D.model.classes.indexOf("High"),t=rows[0],contrib=D.feats.map((n,i)=>({n,v:D.model.coef[hi][i]*t.z[i],x:t.f[i]})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v));
 const vocab=tok(c.doc),vc=vocab.length?vocab.filter(w=>IDF.has(w)).length/vocab.length:0;
 return{rows,best,cov,nov,contrib,vc,A,units:c.units}}
Core.pair=(a,b)=>{const A=rep(a),B=rep(b),S=sim(A,B),f=feats(A,B,S);return{f,S,A,B,...predict(f)}};Core.predict=predict;
Core.init=d=>{D=d;IDF=new Map(Object.entries(d.idf));STOP=new Set(d.stop);CACHE.clear()};
Core.parse=parse;Core.tok=tok;Core.rep=rep;Core.feats=feats;Core.analyze=analyze;Core.sim=sim;Core.cos=cos;Core.data=()=>D;
root.Core=Core;if(typeof module!=="undefined")module.exports=Core;
})(typeof window!=="undefined"?window:globalThis);
