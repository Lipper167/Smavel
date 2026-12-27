(()=>{
  const destination=document.querySelector('[name=country]');
  const read=(key,fallback)=>{try{return JSON.parse(localStorage.getItem(key))??fallback}catch{return fallback}};
  function store(key,value){
    try{localStorage.setItem(key,JSON.stringify(value));return true}catch{return false}
  }
  function theme(dark){
    document.documentElement.classList.toggle('dark',dark);
    $('theme').setAttribute('aria-pressed',String(dark));
    put('theme',dark?'Light mode':'Dark mode');
  }
  theme(read('smavel-dark',false));
  $('theme').onclick=()=>{
    const dark=!document.documentElement.classList.contains('dark');
    theme(dark);
    store('smavel-dark',dark);
  };

  const svg=(name,attributes)=>{
    const element=document.createElementNS('http://www.w3.org/2000/svg',name);
    for(const [key,value] of Object.entries(attributes))element.setAttribute(key,value);
    return element;
  };
  let saved=read('smavel-saved',[]);
  saved=Array.isArray(saved)?saved.filter(x=>typeof x==='string'):[];
  let current,geo,environment,loading;
  function choose(name){
    if(!name)return;
    destination.value=name;
    destination.dispatchEvent(new Event('input',{bubbles:true}));
    destination.focus();
    $('find').scrollIntoView({behavior:scrollMode()});
    markMap(name);
  }
  function bookmarks(){
    $('saved').replaceChildren();
    put('saved-count',saved.length?'('+saved.length+')':'');
    for(const name of saved){
      const button=node('button',name);
      button.type='button';
      button.onclick=()=>choose(name);
      $('saved').append(button);
    }
    const active=saved.includes(current?.country);
    put('save-place',active?'Remove from saved':'Save destination');
    $('save-place').setAttribute('aria-pressed',String(active));
  }
  $('save-place').onclick=()=>{
    const name=current.country;
    saved=saved.includes(name)?saved.filter(x=>x!==name):[name,...saved];
    put('save-status',store('smavel-saved',saved)?'':'Saved for this tab only.');
    bookmarks();
  };
  bookmarks();

  function markMap(name){
    if(!geo)return;
    const entry=geo.find(x=>x.name===name);
    $('map-select').value=entry?.name||'';
    $('world').querySelectorAll('circle').forEach(dot=>{
      const selected=dot.dataset.name===name;
      dot.setAttribute('r',selected?9:4);
      dot.classList.toggle('selected',selected);
    });
    if(entry)put('map-caption',entry.capital+' / '+name+' · Natural Earth and World Bank');
  }
  $('map-select').onchange=()=>markMap($('map-select').value);
  $('map-use').onclick=()=>choose($('map-select').value);
  $('explore').ontoggle=async()=>{
    if(!$('explore').open||geo)return;
    try{
      const response=await fetch('/api/map');
      if(!response.ok)throw Error();
      geo=(await response.json()).sort((a,b)=>a.name.localeCompare(b.name));
      $('world').append(svg('image',{href:'/explore/land.svg',width:1080,height:540}));
      for(const place of geo){
        const dot=svg('circle',{cx:(180+place.longitude)*3,cy:(90-place.latitude)*3,r:4});
        dot.dataset.name=place.name;
        const tip=svg('title',{});
        tip.textContent=place.capital+' / '+place.name;
        dot.append(tip);
        dot.onclick=()=>choose(place.name);
        $('world').append(dot);
        $('map-select').append(new Option(place.name,place.name));
      }
      markMap(destination.value);
    }catch{put('map-caption','Map unavailable. Search by country above.')}
  };

  function chart(model){
    const plot=model.plot,host=$('projection');
    host.replaceChildren();
    put('dot-info','');
    if(!plot){put('cluster-stats','Insufficient shared indicators for a cluster plot.');return}
    put('cluster-stats',model.sample_size+' countries · '+model.cluster_count+' groups · Silhouette '+model.silhouette+' · '+plot.variance+'% variance shown');
    const figure=svg('svg',{viewBox:'0 0 640 280','aria-label':'PCA view of country clusters'});
    const scale=(column,length)=>{
      const values=plot.points.map(p=>p[column]);
      const low=Math.min(...values),span=Math.max(...values)-low;
      return n=>span?(n-low)*length/span:length/2;
    };
    const x=scale(1,580),y=scale(2,224);
    for(const [cx,cy,dx,dy] of [[30,248,610,248],[30,24,30,248]]){
      figure.append(svg('line',{x1:cx,y1:cy,x2:dx,y2:dy,stroke:'currentColor',opacity:.25}));
    }
    for(const [text,tx,ty] of [['PC 1',300,273],['PC 2',10,16]]){
      const label=svg('text',{x:tx,y:ty,fill:'currentColor','font-size':13});
      label.textContent=text;
      figure.append(label);
    }
    const points=plot.points.map(([name,a,b,group],index)=>{
      const chosen=index===plot.target;
      const dot=svg('circle',{cx:30+x(a),cy:248-y(b),r:chosen?8:5,
        fill:['#1eaa84','#ee963d','#9185eb'][group],stroke:chosen?'currentColor':'none','stroke-width':3});
      const tip=svg('title',{});
      tip.textContent=name+' / Group '+(group+1);
      dot.append(tip);
      dot.onclick=()=>put('dot-info',tip.textContent);
      if(chosen)dot.onclick();
      figure.append(dot);
      return dot;
    });
    figure.append(points[plot.target]);
    host.append(figure);
  }

  function bars(host,items){
    host.replaceChildren();
    const max=Math.max(1,...items.map(item=>item.size));
    for(const item of items){
      const row=node('div',''),track=node('div',''),bar=node('i','');
      row.className='mini-bar'+(item.highlight?' marked':'');
      bar.style.width=(100*item.size/max)+'%';
      track.append(bar);
      row.append(node('span',item.label),track,node('span',item.value));
      host.append(row);
    }
  }
  const modes={'National rail':35.49,'Coach':27.33,'Tram':28.61,'Bus':96.5,'Short flight':151.02,'Long flight':147.87};
  for(const name of Object.keys(modes))$('mode').append(new Option(name,name));
  function carbon(){
    const input=$('distance'),people=$('travellers'),mode=$('mode').value;
    const km=input.valueAsNumber*people.valueAsNumber;
    if(!Number.isFinite(km)||!input.validity.valid||!people.validity.valid){
      put('emissions','Enter a distance and a valid traveller count.');
      $('transport-bars').replaceChildren();
      return;
    }
    const kg=factor=>(km*factor/1000).toLocaleString(undefined,{maximumFractionDigits:2})+' kg';
    put('emissions',kg(modes[mode])+' CO₂e for '+people.value+' traveller(s) by '+mode.toLowerCase());
    bars($('transport-bars'),Object.entries(modes).map(([name,factor])=>({
      label:name,size:factor*km,value:kg(factor),highlight:name===mode
    })));
  }
  for(const id of ['distance','mode','travellers'])$(id).addEventListener('input',carbon);
  carbon();

  function months(){
    if(!environment?.months?.length)return;
    const target=Number($('comfort').value);
    const score=row=>Math.abs(row.temperature-target)+row.rain/25;
    const best=environment.months.reduce((a,b)=>score(a)<=score(b)?a:b);
    const month=(row,length)=>new Date(2000,row.month-1,1).toLocaleString('en',{month:length});
    put('best-month',month(best,'long')+' is the closest match to '+target+' °C with a preference for drier weather. '+environment.start+'–'+environment.end+' averages / bars show rainfall.');
    bars($('months'),environment.months.map(row=>({label:month(row,'short'),size:row.rain,
      value:row.temperature+' °C · '+row.rain+' mm',highlight:row===best})));
  }
  $('comfort').oninput=months;
  async function season(){
    if(!$('season').open||!current||loading===current||(environment&&!environment.partial))return;
    const report=loading=current;
    put('conditions','Loading capital weather history and air quality…');
    try{
      const response=await fetch('/api/environment/'+encodeURIComponent(report.code));
      if(!response.ok)throw Error();
      const data=await response.json();
      if(current!==report)return;
      environment=data;
      const air=data.air;
      put('conditions',data.capital+' / '+(air?'US AQI '+air.aqi+(air.pm!=null?' · PM2.5 '+air.pm+' µg/m³':'')+' · '+air.time.replace('T',' ')+' local':'Air quality unavailable.')+
        (data.months.length?'':' Complete five-year climate history unavailable.'));
      $('month-tools').hidden=!data.months.length;
      months();
      if(!air||!data.months.length)environment.partial=true;
    }catch{
      if(current===report)put('conditions','Capital data unavailable. Reopen to retry.');
    }finally{if(loading===report)loading=null}
  }
  $('season').ontoggle=season;
  window.updateExplore=report=>{
    if(current?.country!==report.country)$('distance').value='';
    current=report;
    environment=null;
    $('month-tools').hidden=true;
    bookmarks();
    markMap(report.country);
    chart(report.ml);
    carbon();
    season();
  };
})();
