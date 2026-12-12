'use strict';
const form = document.querySelector('form');
const windowSelect = document.querySelector('#window');
const syncDates = () => document.querySelectorAll('.custom-date').forEach(el => { const active = windowSelect.value === 'custom'; el.hidden = !active; el.querySelector('input').required = active; });
syncDates(); windowSelect.addEventListener('change', syncDates);
form.addEventListener('submit', () => { document.querySelector('#loading').hidden = false; document.querySelector('#analyze-button').disabled = true; });
window.addEventListener('pageshow', () => { document.querySelector('#loading').hidden = true; document.querySelector('#analyze-button').disabled = false; });
const names = [{name:'Team Fortress 2',id:440},{name:'Counter-Strike 2',id:730}];
for (const input of form.querySelectorAll('input[list]')) {
  let timer, sequence = 0;
  const list = document.getElementById(input.getAttribute('list'));
  const fill = games => { list.replaceChildren(); for (const g of games) { const o = document.createElement('option'); o.value = String(g.id); o.label = g.name; list.append(o); } };
  fill(names);
  input.addEventListener('input', () => { clearTimeout(timer); const seq = ++sequence; const q = input.value.trim(); fill(names.filter(g => g.name.toLowerCase().includes(q.toLowerCase()))); if (form.elements.source.value !== 'live' || q.length < 2 || /^\d+$/.test(q)) return; timer = setTimeout(async () => { try { const response = await fetch('/suggest?q='+encodeURIComponent(q)); const games = await response.json(); if(seq===sequence && form.elements.source.value==='live') fill(games); } catch (_) {} }, 400); });
}
const svgNS = 'http://www.w3.org/2000/svg';
function trend(chart, index) {
  const points = JSON.parse(chart.dataset.trends)[index].points;
  chart.replaceChildren();
  const series = [['Positive','#6bc98c'],['Mixed','#e0b768'],['Negative','#e37b80'],['Recommended','#66c0f4']];
  const legend=document.createElement('div'); legend.className='trend-legend';
  for(const [label,color] of series){const span=document.createElement('span');span.textContent=label;span.style.color=color;legend.append(span);} chart.append(legend);
  const svg=document.createElementNS(svgNS,'svg'); svg.setAttribute('viewBox','0 0 800 235'); svg.setAttribute('role','img');svg.setAttribute('aria-label','Sample sentiment and Steam recommendation rates over time');
  function el(tag,attrs,text){const node=document.createElementNS(svgNS,tag);for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);if(text!==undefined)node.textContent=text;svg.append(node);return node;}
  const dates=points.map(p=>Date.parse(p.period_start_utc+'T00:00:00Z')); const span=dates.at(-1)-dates[0];
  const x=i=>span?55+710*(dates[i]-dates[0])/span:410;const y=v=>190-1.65*v;
  for(const pct of [0,25,50,75,100]){el('line',{x1:55,x2:765,y1:y(pct),y2:y(pct),stroke:'#435266'});el('text',{x:48,y:y(pct)+4,fill:'#aab9c9','text-anchor':'end','font-size':12},pct+'%');}
  const value=(p,i)=>i===3?p.pct_steam_recommended:100*p.predicted_sentiment[series[i][0].toLowerCase()]/p.n_reviews;
  series.forEach(([label,color],j)=>{for(let i=0;i<points.length;i++){const p=points[i];const v=value(p,j);const c=el('circle',{cx:x(i),cy:y(v),r:3,fill:color,opacity:p.sufficient_sample?1:0.5});const t=document.createElementNS(svgNS,'title');t.textContent=`${p.period_start_utc}: ${label} ${v.toFixed(1)}%, n=${p.n_reviews}`;c.append(t);if(i>0&&p.sufficient_sample&&points[i-1].sufficient_sample){el('line',{x1:x(i-1),y1:y(value(points[i-1],j)),x2:x(i),y2:y(v),stroke:color,'stroke-width':1.5});}}});
  if(points.length){el('text',{x:55,y:215,fill:'#aab9c9','font-size':12},points[0].period_start_utc);if(points.length>1)el('text',{x:765,y:215,fill:'#aab9c9','font-size':12,'text-anchor':'end'},points.at(-1).period_start_utc);}
  chart.append(svg);const details=document.createElement('details');const summary=document.createElement('summary');summary.textContent='View trend data';details.append(summary);const table=document.createElement('table');const head=table.createTHead().insertRow();for(const text of ['Period (UTC)','Reviews','Positive','Mixed','Negative','Recommended','Sample']){const th=document.createElement('th');th.textContent=text;head.append(th);}const tbody=table.createTBody();for(const p of points){const row=tbody.insertRow();for(const v of [p.period_start_utc,p.n_reviews,...series.map((_,j)=>value(p,j).toFixed(1)+'%'),p.sufficient_sample?'OK':'Low sample'])row.insertCell().textContent=v;}details.append(table);chart.append(details);
}
for(const report of document.querySelectorAll('.game-report')){
  const art=report.querySelector('.game-art');if(art){art.addEventListener('error',()=>art.hidden=true);if(art.complete&&!art.naturalWidth)art.hidden=true;}
  const chart=report.querySelector('.trend-chart');const freq=report.querySelector('.trend-frequency');trend(chart,+freq.value);freq.addEventListener('change',()=>trend(chart,+freq.value));
  const select=cls=>report.querySelector('.'+cls);const tbody=report.querySelector('.review-table tbody');const rows=[...tbody.rows];const records=JSON.parse(report.dataset.export);
  const controls=['review-search','review-sentiment','review-praise','review-complaints','review-sort'].map(select);
  function filter(){const [query,sent,praise,complaint,sort]=controls.map(c=>c.value);const q=query.toLowerCase().trim();let count=0;for(const row of rows){const d=row.dataset;row.hidden=!(row.textContent.toLowerCase().includes(q)&&(!sent||d.sentiment===sent)&&(!praise||JSON.parse(d.praise).includes(praise))&&(!complaint||JSON.parse(d.complaints).includes(complaint)));if(!row.hidden)count++;}const ordered=[...rows].sort((a,b)=>sort==='long'?b.querySelector('.review-text').textContent.length-a.querySelector('.review-text').textContent.length:sort==='old'?Date.parse(a.dataset.date)-Date.parse(b.dataset.date):Date.parse(b.dataset.date)-Date.parse(a.dataset.date));tbody.append(...ordered);select('filter-count').textContent=`Showing ${count} of ${rows.length} reviews`;}
  for(const c of controls)c.addEventListener('input',filter);select('clear-filters').addEventListener('click',()=>{controls.forEach((c,i)=>c.value=i===4?'new':'');filter();});
  for(const btn of report.querySelectorAll('.theme-link'))btn.addEventListener('click',()=>{controls.forEach((c,i)=>c.value=i===4?'new':'');select('review-'+btn.dataset.kind).value=btn.dataset.theme;const details=report.querySelector('details:has(.review-table)');details.open=true;filter();details.scrollIntoView({block:'start'});});
  function download(text,ext,mime){const a=document.createElement('a');const url=URL.createObjectURL(new Blob([text],{type:mime}));a.href=url;a.download='steam-'+report.dataset.appid+'-v5.'+ext;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  select('export-json').addEventListener('click',()=>download(JSON.stringify({appid:+report.dataset.appid,model:'v5',...JSON.parse(report.dataset.summary),reviews:records},null,2),'json','application/json'));
  select('export-csv').addEventListener('click',()=>{const keys=Object.keys(records[0]||{});const cell=v=>{let s=typeof v==='object'&&v!==null?JSON.stringify(v):String(v??'');if(/^[\s]*[=+@-]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"';};download([keys.map(cell).join(','),...records.map(r=>keys.map(k=>cell(r[k])).join(','))].join('\r\n'),'csv','text/csv;charset=utf-8');});filter();
}
