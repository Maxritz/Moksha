// Usage: node tests/pf_stats.mjs results/prefill/engine.csv
import {readFileSync} from 'node:fs';
const records=readFileSync(process.argv[2],'utf8').trim().split(/\r?\n/).slice(1);
const names=['grouped','rows4','rows4_iq3','packed4','packed4_iq3'];
const samples=names.map(()=>[]);
for(const line of records){
    const [id,k,ms]=line.split(',').map(Number);
    if(samples[k].length!==id || !(ms>0))throw Error('invalid sample');
    samples[k].push(ms);
}
if(samples.some(x=>x.length<10 || x.length!==samples[0].length))throw Error('incomplete');
const sorted=x=>x.slice().sort((a,b)=>a-b);
const median=x=>{let s=sorted(x);return .5*(s[s.length>>1]+s[(s.length-1)>>1]);};
let seed=42;
const pick=n=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/2**32*n)|0;
function ci(x){
    const boot=sorted(Array.from({length:10000},()=>median(x.map(()=>x[pick(x.length)]))));
    return [boot[249],boot[9749]];
}
const results=samples.map((x,i)=>{
    const med=median(x),mean=x.reduce((a,b)=>a+b)/x.length;
    const dev=x.map(v=>Math.abs(v-med)),mad=median(dev);
    const sd=Math.sqrt(x.reduce((s,t)=>s+(t-mean)**2,0)/(x.length-1));
    const pct=x.map((v,j)=>100*(1-v/samples[1][j]));
    return {variant:names[i],runs:x.length,median_ms:med,median_ci:ci(x),mad,min:Math.min(...x),
        p95:sorted(x)[Math.ceil(x.length*.95)-1],mean,sd,cv_pct:100*sd/mean,outliers:dev.filter(v=>v>3*mad).length,
        reduction_vs_rows4_pct:median(pct),paired_ci:ci(pct)};
});
console.log(JSON.stringify({reference_status:'UNVERIFIED_REFERENCE',scope:'synthetic engine, FP64 oracle only for IQ3_S test inputs',results},
    (k,v)=>typeof v==='number'?+v.toFixed(3):v,2));
