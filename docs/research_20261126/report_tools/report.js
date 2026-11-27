
const all=JSON.parse(document.getElementById('radial-data').textContent).storms;
const ss=document.getElementById('storm-select'),cc=document.getElementById('class-select');
all.forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=s.storm;ss.append(o)});
function draw(){const s=all[+ss.value],c=+cc.value,W=900,H=380,L=65,R=30,T=30,B=100;
 const valid=s.rings.flatMap(r=>['reference','baseline','candidate'].map(k=>r[k]===null?null:r[k][c]*100)).filter(v=>v!==null),max=Math.max(10,Math.ceil(Math.max(...valid)*1.15/10)*10);
 const x=v=>L+v/500*(W-L-R),y=v=>H-B-v/max*(H-T-B);let a=[];
 for(let t=0;t<=5;t++){let z=max*t/5;a.push(`<line x1="${L}" y1="${y(z)}" x2="${W-R}" y2="${y(z)}" stroke="#e2eaee"/><text x="${L-12}" y="${y(z)+5}" text-anchor="end" font-size="14">${z.toFixed(0)}%</text>`)}
 [0,100,200,300,400,500].forEach(z=>a.push(`<text x="${x(z)}" y="${H-B+24}" text-anchor="middle" font-size="14">${z}</text>`));
 [['reference','雷达参考','#203343',''],['baseline','交叠微波 D','#2463a0','7 4'],['candidate','扩展微波 E','#138476','']].forEach(([key,label,col,dash],j)=>{let path='',open=false;s.rings.forEach(r=>{if(r[key]===null){open=false;return}let xx=x(r.center_km),yy=y(r[key][c]*100);path+=(open?'L':'M')+xx+' '+yy+' ';open=true;a.push(`<circle cx="${xx}" cy="${yy}" r="4" fill="${col}"/>`)});a.push(`<path d="${path}" fill="none" stroke="${col}" stroke-width="2.2" stroke-dasharray="${dash}"/><line x1="${180+j*215}" y1="360" x2="${208+j*215}" y2="360" stroke="${col}" stroke-width="3" stroke-dasharray="${dash}"/><text x="${218+j*215}" y="365" font-size="15">${label}</text>`)});
 a.push(`<text x="450" y="318" text-anchor="middle" font-size="14">距已知中心的半径（km）</text>`);document.getElementById('radial-plot').innerHTML=a.join('');document.getElementById('radial-description').textContent=s.storm+' · 每环至少 10 个有效参考格；仅显示实际有参考的径向部分。';}
ss.addEventListener('change',draw);cc.addEventListener('change',draw);draw();
