
(function(){
 var b=document.getElementById('theme');
 if(b)b.onclick=function(){var r=document.documentElement,cur=r.dataset.theme||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');
  r.dataset.theme=cur==='dark'?'light':'dark';try{localStorage.setItem('theme',r.dataset.theme)}catch(e){};document.dispatchEvent(new Event('themechange'));};
 document.querySelectorAll('table.sortable').forEach(function(t){
  t.querySelectorAll('th.sort').forEach(function(th,i){th.tabIndex=0;
   var go=function(){var idx=Array.prototype.indexOf.call(th.parentNode.children,th),body=t.tBodies[0],rows=[].slice.call(body.rows),
    asc=th.getAttribute('aria-sort')!=='ascending';t.querySelectorAll('th').forEach(function(x){x.removeAttribute('aria-sort')});
    th.setAttribute('aria-sort',asc?'ascending':'descending');
    rows.sort(function(a,b){var x=a.cells[idx].dataset.v,y=b.cells[idx].dataset.v;
     if(x===undefined){x=a.cells[idx].textContent;y=b.cells[idx].textContent;return asc?x.localeCompare(y):y.localeCompare(x)}
     return asc?(+x)-(+y):(+y)-(+x)});rows.forEach(function(r){body.appendChild(r)})};
   th.onclick=go;th.onkeydown=function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}}})});
 document.querySelectorAll('[data-seg]').forEach(function(g){var name=g.dataset.seg;
  g.querySelectorAll('button').forEach(function(btn){btn.onclick=function(){
   g.querySelectorAll('button').forEach(function(x){x.setAttribute('aria-pressed',x===btn)});
   document.querySelectorAll('[data-pane="'+name+'"]').forEach(function(p){p.hidden=p.dataset.key!==btn.dataset.key})}})});
})();
