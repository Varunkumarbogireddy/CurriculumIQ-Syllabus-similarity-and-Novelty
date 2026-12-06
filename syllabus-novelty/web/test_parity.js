// node web/test_parity.js  -> checks the JS port against the Python parser/features/model
const fs=require('fs'),Core=require('./core.js'),D=JSON.parse(fs.readFileSync('web/data.json'));Core.init(D);
let bad=0,n=0;
for(const c of D.courses){const raw=fs.readFileSync('data/raw/syllabi/'+c.id+'.txt','utf8'),p=Core.parse(raw);n++;
 const same=JSON.stringify(Core.tok(p.doc))===JSON.stringify(Core.tok(c.doc))&&JSON.stringify(p.units.map(u=>u[0]))===JSON.stringify(c.units.map(u=>u[0]))&&p.books===c.books&&p.pre===c.pre&&p.obj===c.obj;
 if(!same){bad++;if(bad<3)console.log('parser mismatch',c.id)}}
console.log('parser parity:',n-bad,'/',n);
// full pipeline sanity on labelled pairs
const pairs=fs.readFileSync('data/processed/pairs.csv','utf8').trim().split('\n').slice(1).map(l=>l.split(',')),byId=Object.fromEntries(D.courses.map(c=>[c.id,c]));
let ok=0,tot=0;for(const [a,b,lab] of pairs.slice(0,400)){const A=Core.rep(byId[a]),B=Core.rep(byId[b]),f=Core.feats(A,B);
 const M=D.model,z=f.map((x,i)=>(x-M.mean[i])/M.scale[i]);const lg=M.coef.map((w,k)=>w.reduce((s,x,i)=>s+x*z[i],M.icpt[k]));const cls=M.classes[lg.indexOf(Math.max(...lg))];tot++;if(cls===lab)ok++}
console.log('JS accuracy on 400 labelled pairs (in-sample):',(ok/tot).toFixed(3));
const t=Date.now(),r=Core.analyze({...byId['CSE101'],id:'UPLOADED'},'CSE101');console.log('analyze ms',Date.now()-t,'| top',r.rows[0].o.id,r.rows[0].sim.toFixed(2),r.rows[0].cls,'| novelty',r.nov.toFixed(2),'| vocab',r.vc.toFixed(2));
const q=Core.parse(fs.readFileSync('/home/claude/samples/sample_03_quantum_gravity_novel.txt','utf8')),rq=Core.analyze(q);console.log('novel sample: vocab',rq.vc.toFixed(2),'novelty',rq.nov.toFixed(2));
