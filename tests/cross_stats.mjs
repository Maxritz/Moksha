// Run with node tests/cross_stats.mjs results/cross/bench.csv
import {readFileSync} from 'node:fs';
const rows=readFileSync(process.argv[2],'utf8').trim().split(/\r?\n/).slice(1);
const sets=new Map();
for(const line of rows) {
    const [name,i,a,b]=line.split(',');
    if(!sets.has(name)) sets.set(name,[]);
    const v=sets.get(name);
    if(+i!==v.length+1 || !(+a>0 && +b>0)) throw Error(line);
    v.push([+a,+b]);
}
const sorted=x=>x.slice().sort((a,b)=>a-b);
const median=x=>{let s=sorted(x);return .5*(s[s.length>>1]+s[(s.length-1)>>1]);};
let seed=42;
const pick=n=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/2**32*n)|0;
function ci(x){
    const boot=sorted(Array.from({length:10000},()=>median(x.map(()=>x[pick(x.length)]))));
    return [boot[249],boot[9749]];
}
function stats(x){
    const med=median(x),mean=x.reduce((a,b)=>a+b)/x.length;
    const dev=x.map(v=>Math.abs(v-med)),mad=median(dev);
    const sd=Math.sqrt(x.reduce((s,t)=>s+(t-mean)**2,0)/(x.length-1));
    return {median_ms:med,ci:ci(x),mad,min:Math.min(...x),p95:sorted(x)[Math.ceil(x.length*.95)-1],
        mean,sd,cv_pct:100*sd/mean,outliers:dev.filter(z=>z>3*mad).length};
}
const results={};
for (const [name,v] of sets) {
    const delta=v.map(([a,b])=>100*(a-b)/a);
    const range=ci(delta),gain=median(delta);
    results[name]={pairs:v.length,base:stats(v.map(x=>x[0])),patched:stats(v.map(x=>x[1])),
        median_paired_reduction_pct:gain,ci95:range,
        timing_signal:v.length<10?'insufficient':range[0]>0&&gain>5?'faster':range[1]<0&&gain< -5?'slower':'inconclusive'};
}
console.log(JSON.stringify({status:'UNVERIFIED_REFERENCE',results},(k,v)=>typeof v==='number'?+v.toFixed(3):v,2));
