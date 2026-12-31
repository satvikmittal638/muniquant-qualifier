"""Build a portable HTML from exact 170-day replays, no remote dependencies."""
from deep_check import DATES, HERE, VARIANTS, BREAK, N, sim
import json

names={'current':'Current short','add weak long':'Add weak long','threshold .55':'Lower cutoff to 0.55',
       'constant':'Fixed 20% target','early close':'Exit one hour early','60% ideal':'60% with immediate fills',
       '60% staged':'60% with staged fills','one bar late':'One bar late','double fee':'Double costs'}
windows=[[str(DATES[j].date()),str(DATES[j+169].date())] for j in range(BREAK,N-169)]
replays={label:[[round(float(x),7) for x in sim(j,j+170,**VARIANTS[key])] for j in range(BREAK,N-169)]
         for key,label in names.items()}
layout="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Challenge 11 | 170-day replays</title>
<style>
*{box-sizing:border-box}body{background:#f1f5f5;color:#153445;font:16px/1.45 -apple-system,BlinkMacSystemFont,Arial,sans-serif;margin:0}
main{max-width:1090px;margin:auto;padding:32px 22px}h1{font-size:clamp(29px,4vw,43px);line-height:1.1;letter-spacing:-.035em;margin:.35em 0}
p{margin:.45em 0;color:#476275}small{font-weight:700;letter-spacing:.12em;color:#097a72}
article{background:white;padding:24px;border-radius:14px;border:1px solid #d5e1e2;margin:20px 0}
header,.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
select,button{font:inherit;background:white;padding:8px 12px;border-radius:7px;color:inherit;border:1px solid #bed2d2;cursor:pointer}
select{max-width:100%}svg{width:100%;display:block;cursor:crosshair;margin-top:12px}
input{display:block;width:94%;margin:0 1% 20px 5%;accent-color:#097a72;cursor:pointer}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:12px 0}
td,th{padding:10px 5px;text-align:right;border-bottom:1px solid #e0eaeb}th{font-size:13px;color:#506977}
td:first-child,th:first-child{text-align:left}tr:nth-child(2){color:#097a72}tr:nth-child(3){color:#b44820}
.note{font-size:14px}.keys{display:flex;gap:18px;font-weight:600;flex-wrap:wrap}
@media(max-width:580px){main{padding:24px 10px}article{padding:14px}td,th{font-size:12px}.keys{font-size:13px}svg text{font-size:19px}}
</style><main>
<small>MUNIQUANT &nbsp; / &nbsp; CHALLENGE 11 &nbsp; / &nbsp; RESEARCH</small>
<h1>How much does the window matter?</h1>
<p>Compare 352 rolling sessions of 170 days each. Adjacent windows share 169 days, so they give very similar evidence.</p>
<article><header><strong>Hourly Sharpe after costs</strong><select id="choice" aria-label="Comparison strategy"></select></header>
<p class="keys"><span style="color:#097a72">━━ &nbsp; Current short</span><span id="legend" style="color:#b44820"></span></p>
<svg id="plot" viewBox="0 0 970 320" role="img" aria-label="Rolling hourly Sharpe. Adjust the slider for exact values."></svg>
<input type="range" min="0" max="351" value="351" id="cursor" aria-label="Selected 170-day window">
<div class="row"><strong id="dates"></strong><div><button id="prev">Previous</button> <button id="last">Latest</button> <button id="next">Next</button></div></div>
<table id="results" aria-live="polite"></table>
<p id="summary"></p><p class="note" id="meaning"></p></article>
<p class="note">The current bot shorts positive pre-open PRODUCTION news of strength ≥ 0.60. It targets 20% at 30 bp hourly volatility, subject to a maximum of five lots and 25% of equity. A qualifying next day extends the position.</p>
<p class="note">Each window starts flat with $1 million and includes 2,040 hourly equity returns. Trades cost 2.5 bp per side unless doubled. Simulated dates are from challenge 11 only. All comparisons are retrospective.</p>
</main>
<script>
const dates=WINDOWS, data=REPLAYS, keys=Object.keys(data), get=id=>document.getElementById(id);
const base=data[keys[0]], pick=get('choice'), slide=get('cursor'), n=dates.length;
const notes=['','Long on pre-open positive PRODUCTION days below 0.55, in addition to the existing short. Immediate fills are assumed.','A single extra day in these 521 days drives the difference.','No volatility scaling. The current lot and equity caps still apply.','At 19:00 the bot closes even if the next day qualifies.','This idealized case fills all clips together and allows up to 20 lots and 100% of equity.','Only one five-lot clip fills per bar. The target allows up to 20 lots and 100% of equity.','Entry, resize and exit all move one bar later, except mandatory liquidation.','The simulated order cost rises to five basis points per side.'];
keys.slice(1).forEach((k,i)=>{const o=document.createElement('option');o.value=i+1;o.textContent=k;pick.append(o)});
const x=i=>54+902*i/(n-1), row=(label,v)=>'<tr><td>'+label+'</td><td>'+v[1].toFixed(4)+'</td><td>'+(100*v[0]).toFixed(2)+'%</td><td>'+v[2]+'</td></tr>';
function draw(){
 const i=+slide.value, k=keys[+pick.value], other=data[k], both=[base,other], a=both.flat().map(v=>v[1]);
 const low=Math.floor(Math.min(0,...a)*50)/50, hi=Math.ceil(Math.max(...a)*50)/50;
 const y=v=>278-252*(v-low)/(hi-low);let s='';
 for(let j=low;j<=hi+.001;j+=.02){s+='<path d="M54 '+y(j)+'H956" stroke="#dce5e5"/><text x="46" y="'+(y(j)+5)+'" text-anchor="end" fill="#506977">'+j.toFixed(2)+'</text>'}
 for(let j of [0,88,176,264,351])s+='<text x="'+x(j)+'" text-anchor="middle" y="307" fill="#506977">'+dates[j][1].slice(0,7)+'</text>';
 s+='<path d="M'+x(i)+' 16V279" stroke="#556b79" stroke-dasharray="4 4"/>';
 for(let q of [1,0]){
 const color=q?'#c85526':'#097a72';
 s+='<polyline fill="none" stroke="'+color+'" stroke-width="2.5" points="'+both[q].map((v,j)=>x(j)+','+y(v[1])).join(' ')+'"/>';
 s+='<circle cx="'+x(i)+'" cy="'+y(both[q][i][1])+'" r="5" fill="'+color+'" stroke="white"/>'}
 get('plot').innerHTML=s;get('legend').textContent='━━  '+k;
 get('dates').textContent=dates[i].join('   –   ');
 get('results').innerHTML='<tr><th>Strategy</th><th>Sharpe</th><th>Net return</th><th>Trades</th></tr>'+row(keys[0],base[i])+row(k,other[i]);
 const diff=other.map((v,j)=>v[1]-base[j][1]).sort((a,b)=>a-b), med=(diff[175]+diff[176])/2;
 get('summary').textContent='Across all windows the median change in Sharpe was '+(med>0?'+':'')+med.toFixed(4)+'. The comparison had higher Sharpe in '+diff.filter(v=>v>0).length+' of 352 windows.';
 get('meaning').textContent=notes[+pick.value];
}
function move(v){slide.value=Math.max(0,Math.min(n-1,v));draw()}
get('prev').onclick=()=>move(+slide.value-1);get('next').onclick=()=>move(+slide.value+1);get('last').onclick=()=>move(n-1);
get('plot').onclick=e=>{let r=get('plot').getBoundingClientRect();move(Math.round(((e.clientX-r.left)/r.width*970-54)/902*(n-1)))};
slide.oninput=pick.onchange=draw; draw()
</script></html>"""
(HERE/'explorer.html').write_text(layout.replace('WINDOWS',json.dumps(windows)).replace('REPLAYS',json.dumps(replays)))
