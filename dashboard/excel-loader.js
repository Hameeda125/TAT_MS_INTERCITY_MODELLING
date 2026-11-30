// Parses the TAT workbook's Trip_Input sheet (cached formula values saved by Excel) into dashboard trip objects.
(function(){
  let xlsxP=null;
  const loadXLSX=()=>xlsxP||(xlsxP=new Promise((res,rej)=>{
    if(window.XLSX)return res(window.XLSX);
    const s=document.createElement('script');
    s.src='xlsx.full.min.js';
    s.onload=()=>res(window.XLSX);s.onerror=()=>{xlsxP=null;rej(new Error('Could not load the Excel reader (check internet connection).'))};
    document.head.appendChild(s);
  }));
  const H={id:'Trip ID',pair:'Pair ID',date:'Date',type:'Bus Type',cor:'Corridor',dir:'Direction',start:'Start Time',ok:'Data check',u:'Unique trip',dh:'Net elevation (m)',km:'Distance (km)',tripH:'Trip time incl charging (h)',opH:'Operating time (h)',statH:'Stationary time (h)',movH:'Moving time (h)',spd:'Moving speed (km/h)',rl:'Road-load traction (kWh)',ke:'Inertial energy (kWh)',brake:'Braking energy (kWh)',wheel:'Wheel energy (kWh)',prop:'Propulsion energy (kWh)',aux:'Auxiliary energy (kWh)',idle:'Idle fuel energy (kWh)',regen:'Regen recovered (kWh)',E:'Energy consumed (kWh)',L:'Diesel consumed (L)',grid:'EV grid energy (kWh)',sec:'SEC (kWh/km)',eff:'Efficiency (km/kWh)',kmL:'Fuel economy (km/L)',pt:'Powertrain efficiency (%)',cost:'Energy cost (INR)',cpk:'Cost per km (INR/km)'};
  const TP=['t Charging (min)','t Stop (min)','t Idle (min)','t Inching (min)','t Acc (min)','t Dec (min)','t Cruise (min)'];
  const DP=['d Charging (km)','d Stop (km)','d Idle (km)','d Inching (km)','d Acc (km)','d Dec (km)','d Cruise (km)'];
  const norm=s=>String(s==null?'':s).trim().toLowerCase().replace(/\s+/g,' ');
  const num=v=>{if(v===''||v==null)return null;if(v instanceof Date)return v;const n=+v;return isFinite(n)?n:null};
  const toISO=v=>{if(v instanceof Date)return v.toISOString().slice(0,10);if(typeof v==='number')return new Date(Date.UTC(1899,11,30)+Math.round(v)*864e5).toISOString().slice(0,10);
    const m=String(v).match(/(\d{1,2})[-\/.](\d{1,2})[-\/.](\d{4})/);if(m)return m[3]+'-'+m[2].padStart(2,'0')+'-'+m[1].padStart(2,'0');return null};
  const toHours=v=>{if(typeof v==='number')return (v%1)*24;if(v instanceof Date)return v.getHours()+v.getMinutes()/60;const m=String(v).match(/(\d{1,2}):(\d{2})(?::(\d{2}))?/);return m?+m[1]+m[2]/60+(+(m[3]||0))/3600:0};
  window.TATLoadExcel=async function(file){
    const XLSX=await loadXLSX();
    const wb=XLSX.read(await file.arrayBuffer(),{type:'array'});
    const ws=wb.Sheets['Trip_Input'];
    if(!ws)throw new Error('No "Trip_Input" sheet found in '+file.name+'.');
    const rows=XLSX.utils.sheet_to_json(ws,{header:1,raw:true,defval:''});
    const hi=rows.findIndex(r=>r.some(c=>norm(c)==='trip id'));
    if(hi<0)throw new Error('Could not find the "Trip ID" header row in Trip_Input.');
    const hdr=rows[hi].map(norm),col=n=>hdr.indexOf(norm(n));
    const missing=[...Object.values(H),...TP,...DP].filter(n=>col(n)<0&&!['Road-load traction (kWh)','Inertial energy (kWh)','Braking energy (kWh)'].includes(n));
    if(missing.length>6)throw new Error('Trip_Input headers not recognised (missing: '+missing.slice(0,4).join(', ')+'…).');
    const trips=[];let skipped=0,noCalc=0;
    for(const r of rows.slice(hi+1)){
      const g=k=>{const i=col(H[k]);return i<0?'':r[i]};
      const id=String(g('id')).trim();if(!id)continue;
      const cor=String(g('cor')).trim();
      if(/^test/i.test(cor)){continue}
      if(String(g('ok')).trim().toUpperCase()!=='OK'){skipped++;continue}
      const km=num(g('km')),E=num(g('E')),sec=num(g('sec'));
      if(!km||E==null||sec==null){noCalc++;continue}
      const date=toISO(g('date'));if(!date){skipped++;continue}
      const t={id,pair:String(g('pair')).trim(),date,type:/ev/i.test(String(g('type')))?'EV':'Diesel',cor,dir:String(g('dir')).trim(),start:+toHours(g('start')).toFixed(3),
        t:TP.map(n=>num(r[col(n)])||0),d:DP.map(n=>num(r[col(n)])||0),ok:'OK',u:+(num(g('u'))||0)};
      for(const k of ['dh','km','tripH','opH','statH','movH','spd','rl','ke','brake','wheel','prop','aux','idle','regen','E','L','grid','sec','eff','kmL','pt','cost','cpk'])t[k]=num(g(k));
      for(const k of ['wheel','prop','aux','idle','regen','cost','tripH','spd','pt'])if(t[k]==null)t[k]=0;
      trips.push(t);
    }
    const cls={};const ps=wb.Sheets['01_All_Pairs'];
    if(ps){const pr=XLSX.utils.sheet_to_json(ps,{header:1,raw:true,defval:''});const ph=pr.findIndex(r=>r.some(c=>norm(c)==='pair id')&&r.some(c=>norm(c)==='pair class'));
      if(ph>=0){const pi=pr[ph].map(norm).indexOf('pair id'),ci=pr[ph].map(norm).indexOf('pair class');for(const r of pr.slice(ph+1)){const p=String(r[pi]).trim();if(/^PAIR_/i.test(p)&&!cls[p])cls[p]=String(r[ci]).trim().toUpperCase()}}}
    const byPair={};trips.forEach(t=>(byPair[t.pair]=byPair[t.pair]||[]).push(t));
    for(const t of trips){if(cls[t.pair]){t.cls=cls[t.pair];continue}
      const g=byPair[t.pair]||[],e=g.find(x=>x.type==='EV'),d=g.find(x=>x.type==='Diesel');
      const abs=x=>Date.parse(x.date)/36e5+x.start;t.cls=e&&d&&Math.abs(abs(e)-abs(d))<=3?'STRICT':'NONSTRICT'}
    if(!trips.length)throw new Error(noCalc?'Trips found but calculated columns are empty — open the file in Excel and save it once so formula results are stored.':'No valid trips found in Trip_Input.');
    return {trips,skipped,noCalc,name:file.name};
  };
})();
