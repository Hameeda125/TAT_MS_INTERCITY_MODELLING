(function(root){
  'use strict';
  const number=n=>Number.isFinite(n)?Math.round(n*10000)/10000:null;
  function flatten(value,prefix=''){
    return Object.entries(value||{}).flatMap(([key,v])=>v&&typeof v==='object'&&!Array.isArray(v)?flatten(v,prefix+key+'.'):[[prefix+key,Array.isArray(v)?v.join(', '):v]]);
  }
  function build(r,bundle=root.TAT_BUNDLE){
    const model=bundle.dl.scopes[r.scope], E=r.energyParameters;
    const warnings=[r.warning,r.ev.status!=='CURRENT'?'Model status: '+r.ev.status+'. Saved training data does not match the current dataset, or freshness is unverified.':'',
      'Energy, costs and emissions are physics-based estimates, not meter readings.',
      'Saved pair-LOPO error is not a confidence interval. Reused trip recordings can make this metric optimistic.',
      'Vehicle and passenger settings affect energy and charging calculations; they do not retrain the driving-time model.'].filter(Boolean);
    const summary=[['TAT / Intercity bus study','Trip report'],['Generated (UTC)',new Date().toISOString()],
      ['Input file',r.file||'GPS input'],['Route',r.route?.direction||'Unrecognised'],['Model',r.method],['Scope',r.scope],
      ['Training pairs',r.ev.trainingRows],['Model status',r.ev.status],['Scenario',r.scenario||'Project defaults'],
      ['Trip window',r.window.method],['GPS points used',r.window.rows.length],
      ['First timestamp (as supplied)',new Date(r.window.rows[0].t).toISOString().replace('T',' ').replace('.000Z','')],
      ['Last timestamp (as supplied)',new Date(r.window.rows.at(-1).t).toISOString().replace('T',' ').replace('.000Z','')],
      [],['Metric','Diesel (measured trip)','Electric (predicted trip)'],
      ['Distance (km)',number(r.ice.dist),number(r.ev.dist)],['TAT incl. charging (min)',number(r.ice.tat),number(r.ev.tat)],
      ['Charging / refuelling (min)',number(r.ice.t.CHARGING),number(r.ev.t.CHARGING)],
      ['Energy consumed (kWh)',number(r.eIce.kWh),number(r.eEv.kWh)],
      ['Energy per km (kWh/km)',number(r.eIce.perKm),number(r.eEv.perKm)],
      ['Energy cost (INR)',number(r.eIce.cost),number(r.eEv.cost)],
      ['CO2 (kg)',number(r.eIce.co2),number(r.eEv.co2)],
      ['Diesel (L) / Grid energy (kWh)',number(r.eIce.litres),number(r.eEv.gridKWh)],
      [],['Saved evaluation metric','Value (min)'],['Median absolute error',number(model.accuracy?.medAE)],
      ['MAE',number(model.accuracy?.mae)],['RMSE',number(model.accuracy?.rmse)],
      [],['Warnings and interpretation'],...warnings.map(w=>[w])];
    const phases=[['Phase','Diesel time (min)','EV time (min)','Diesel distance (km)','EV distance (km)'],
      ...root.TAT.PHASES.map(p=>[root.TAT.PHASE_LABEL[p],number(r.ice.t[p]),number(r.ev.t[p]),number(r.ice.d[p]),number(r.ev.d[p])])];
    const assumptions=[['Parameter','Value'],['Scenario',r.scenario||'Project defaults'],['Vehicle specs source',r.specsSource],
      ...flatten(r.specs,'charging.'),...flatten(r.charging.soc,'soc.'),...flatten(E,'energy.')];
    const provenance=[['Parameter','Value'],['Data version',bundle.meta.data_version],['Dataset built (UTC)',bundle.meta.generated_utc],
      ['Modelling commit',bundle.meta.modelling_commit],['Part 1 commit',bundle.meta.part1_commit],
      ['Model script version',model.script_version],['Validation method',model.accuracy?.cv||'Not recorded'],
      ...flatten(model.trained_on_sha256,'trained_on.'),...flatten(bundle.meta.training_sha256,'current_data.'),
      [],['ICE input feature','Value'],...Object.entries(r.iceInputs).map(([k,v])=>[k,number(v)])];
    return {summary,phases,assumptions,provenance,warnings,name:'TAT-'+String(r.file||'trip').replace(/\.[^.]+$/,'').replace(/[^a-zA-Z0-9_-]/g,'_')+'-'+r.scope};
  }
  function workbook(report,XLSX=root.XLSX){
    const wb=XLSX.utils.book_new();
    for(const [name,rows,widths] of [['Trip report',report.summary,[48,42,30]],['Phases',report.phases,[26,23,23,25,25]],
      ['Assumptions',report.assumptions,[46,44]],['Model and inputs',report.provenance,[46,76]]]){
      const ws=XLSX.utils.aoa_to_sheet(rows);ws['!cols']=widths.map(w=>({wch:w}));
      XLSX.utils.book_append_sheet(wb,ws,name);
    }
    return wb;
  }
  const ascii=s=>String((typeof s==='number'?number(s):s)??'—').replace(/₹/g,'Rs ').replace(/→/g,' to ').replace(/↔/g,' / ').replace(/CO₂/g,'CO2').replace(/[–—−]/g,'-').replace(/±/g,'+/-').replace(/[^\x20-\x7e\n]/g,' ');
  function pdf(report,jsPDF=root.jspdf.jsPDF){
    const doc=new jsPDF({unit:'mm',format:'a4'});let y=20;
    const header=()=>{doc.setFont('helvetica','bold');doc.setFontSize(10);doc.setTextColor(36,78,59);doc.text('CoEZET / IIT Madras',18,15);doc.setTextColor(35,40,37);y=25};
    header();
    const room=h=>{if(y+h>277){doc.addPage();header()}};
    function text(s,size=10,bold=false){doc.setFontSize(size);doc.setFont('helvetica',bold?'bold':'normal');const lines=doc.splitTextToSize(ascii(s),174);room(lines.length*5+4);doc.text(lines,18,y);y+=lines.length*5+3}
    function table(rows,widths){
      for(const row of rows){
        if(!row.length){y+=4;continue}
        doc.setFont('helvetica','normal');doc.setFontSize(9);
        const cells=row.map((s,i)=>doc.splitTextToSize(ascii(s),widths[i]-4));
        const h=Math.max(...cells.map(c=>c.length))*4.1+2;room(h);doc.setFont('helvetica','normal');doc.setFontSize(9);
        doc.setDrawColor(215,222,217);doc.line(18,y+h-2,192,y+h-2);
        let x=18;cells.forEach((lines,i)=>{doc.text(lines,x+1,y+2.8);x+=widths[i]});y+=h;
      }
    }
    text('Intercity trip report',22,true);
    if(report.warnings[0]){text('Read with the result',11,true);report.warnings.forEach(w=>text(w,9));}
    table(report.summary.slice(1,report.summary.findIndex(r=>r[0]==='Warnings and interpretation')),[70,52,52]);
    doc.addPage();header();text('Phase breakdown',18,true);table(report.phases,[40,32,32,35,35]);
    y+=8;text('Operating assumptions',18,true);
    const labels={'charging.batteryKWh':'Battery capacity (kWh)','charging.kWhPerKm':'Charging use (kWh/km)','charging.chargingEff':'Charging efficiency','charging.chargerKW':'Charger power (kW)',
      'soc.start':'Departure SOC','soc.min':'Minimum SOC','soc.target':'Target SOC','energy.pax':'Passengers','energy.paxMass':'Passenger mass (kg)',
      'energy.g':'Gravity (m/s2)','energy.descentShare':'Descent recovery share','energy.hvacK':'HVAC factor (kW/C)','energy.hvacSet':'Cabin temperature (C)',
      'energy.temp':'Ambient temperature (C)','energy.idleFuel':'Idle fuel use (L/h)','energy.lhvKWhL':'Fuel energy (kWh/L)',
      'energy.etaCharger':'Grid energy efficiency','energy.tariff':'Electricity (Rs/kWh)','energy.dieselPrice':'Diesel (Rs/L)',
      'energy.efGrid':'Grid CO2 (kg/kWh)','energy.efDiesel':'Diesel CO2 (kg/L)'};
    for(const v of ['EV','Diesel'])for(const [k,label] of Object.entries({kerb:'kerb mass (kg)',crr:'rolling coefficient',kaero:'aero coefficient',acc:'acceleration (m/s2)',etaPT:'powertrain efficiency',regen:'regen share',auxBase:'auxiliary load (kW)',etaEng:'engine efficiency'}))labels['energy.'+v+'.'+k]=v+' '+label;
    const assumptions=report.assumptions.slice(1).map(([k,v])=>[labels[k]||k,v]);
    const split=Math.ceil(assumptions.length/2), paired=[['Parameter','Value','Parameter','Value']];
    for(let i=0;i<split;i++)paired.push([...assumptions[i],...(assumptions[i+split]||['',''])]);
    table(paired,[62,25,62,25]);
    doc.addPage();header();text('Model and input record',18,true);table(report.provenance,[75,99]);
    const count=doc.getNumberOfPages();for(let i=1;i<=count;i++){doc.setPage(i);doc.setFontSize(8);doc.setTextColor(95,102,98);doc.text('TAT study | '+i+' / '+count,18,289)}
    return doc;
  }
  function download(r,type){const report=build(r);if(type==='pdf')pdf(report).save(report.name+'.pdf');else root.XLSX.writeFile(workbook(report),report.name+'.xlsx')}
  root.TATReports={build,workbook,pdf,download};
})(typeof window!=='undefined'?window:globalThis);
