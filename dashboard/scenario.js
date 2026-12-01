/* Shared, browser-local operating assumptions. Source/model data stays unchanged. */
(function(root) {
  'use strict';
  const KEY='tat-operating-assumptions-v1';
  const fields=[
    ['tariff','Electricity tariff (Rs/kWh)',0,1000,0.01,'Costs and load'],
    ['dieselPrice','Diesel price (Rs/L)',0,1000,0.01,'Costs and load'],
    ['pax','Passengers',0,100,1,'Costs and load'],
    ['temp','Ambient temperature (C)',-20,60,1,'Costs and load'],
    ['evKerb','Electric kerb mass (kg)',1000,40000,1,'Vehicle and charging'],
    ['dieselKerb','Diesel kerb mass (kg)',1000,40000,1,'Vehicle and charging'],
    ['batteryKWh','Battery capacity (kWh)',1,2000,1,'Vehicle and charging'],
    ['kWhPerKm','Charging calculation consumption (kWh/km)',0.01,10,0.01,'Vehicle and charging'],
    ['chargerKW','Charger power (kW)',1,1500,1,'Vehicle and charging'],
    ['chargingEff','Charging calculation efficiency (0–1)',0.01,1,0.01,'Vehicle and charging'],
    ['etaCharger','Grid energy efficiency (0–1)',0.01,1,0.01,'Vehicle and charging']
  ];
  function defaults(){
    const E=root.TAT.ENERGY_DEFAULTS, S=root.TAT.MODEL_INFO.defaultSpecs;
    return {tariff:E.tariff,dieselPrice:E.dieselPrice,pax:E.pax,temp:E.temp,
      evKerb:E.EV.kerb,dieselKerb:E.Diesel.kerb,etaCharger:E.etaCharger,...S};
  }
  function validate(values){
    const out={};
    fields.forEach(([key,label,min,max])=>{
      const raw=values[key], n=Number(raw);
      if(raw===''||raw==null||!Number.isFinite(n)||n<min||n>max||(key==='pax'&&!Number.isInteger(n)))
        throw new Error(label+': enter '+(key==='pax'?'a whole number':'a number')+' between '+min+' and '+max+'.');
      out[key]=n;
    });
    return out;
  }
  let custom=null, revision=0;
  function options(){
    const v=custom||defaults(), E=root.TAT.ENERGY_DEFAULTS;
    return {energy:{...E,EV:{...E.EV,kerb:v.evKerb},Diesel:{...E.Diesel,kerb:v.dieselKerb},
      tariff:v.tariff,dieselPrice:v.dieselPrice,pax:v.pax,temp:v.temp,etaCharger:v.etaCharger},
      ...(custom?{specs:{batteryKWh:v.batteryKWh,kWhPerKm:v.kWhPerKm,chargerKW:v.chargerKW,chargingEff:v.chargingEff}}:{}),
      scenario:custom?'Custom operating assumptions':'Project defaults'};
  }
  function set(values){custom=values==null?null:validate(values);revision++;
    try{if(custom)root.localStorage.setItem(KEY,JSON.stringify(custom));else root.localStorage.removeItem(KEY)}catch(_){}
    if(root.dispatchEvent)root.dispatchEvent(new Event('tat-scenario-change'));
  }
  let cachedSource, cachedRevision, cachedTrips;
  function trips(source){
    if(!custom)return source;
    if(source===cachedSource&&revision===cachedRevision)return cachedTrips;
    const E=options().energy, order=['CHARGING','STOP','IDLE','INCH','ACC','DEC','CRUISE'];
    cachedTrips=source.map(row=>{
      const t=Object.fromEntries(order.map((p,i)=>[p,row.t[i]])),d=Object.fromEntries(order.map((p,i)=>[p,row.d[i]]));
      const e=root.TAT.energy(row.type==='EV'?'EV':'Diesel',t,d,row.dh,E),km=row.km;
      return {...row,wheel:e.wheel,prop:e.prop,aux:e.aux,idle:e.idle,regen:e.regen,rl:e.rl,ke:e.ke,brake:e.brake,
        E:e.kWh,L:e.litres??null,grid:e.gridKWh??null,sec:e.perKm,eff:km/e.kWh,kmL:e.litres?km/e.litres:null,
        pt:e.wheel/e.kWh,cost:e.cost,co2:e.co2,cpk:e.cost/km,co2pk:e.co2/km};
    });
    cachedSource=source;cachedRevision=revision;return cachedTrips;
  }
  root.TATScenario={fields,defaults,validate,options,set,trips,get revision(){return revision},get custom(){return custom}};
  function mount(){
    try{const saved=JSON.parse(root.localStorage.getItem(KEY)||'null');if(saved)custom=validate(saved)}catch(_){}
    const host=document.getElementById('scenario-panel');if(!host)return;
    const details=document.createElement('details');details.className='scenario-panel';
    const summary=document.createElement('summary');summary.textContent='Operating assumptions';details.append(summary);
    const note=document.createElement('p');note.textContent='Adjust prices, passenger load and vehicle specifications for this browser. Changes do not retrain the model or alter recorded trip times. Apply settings to recalculate.';details.append(note);
    const form=document.createElement('form');let group;
    fields.forEach(([key,label,min,max,step,section])=>{
      if(!group||group.dataset.section!==section){group=document.createElement('fieldset');group.dataset.section=section;const legend=document.createElement('legend');legend.textContent=section;group.append(legend);form.append(group)}
      const lab=document.createElement('label');lab.textContent=label;const input=document.createElement('input');
      Object.assign(input,{type:'number',name:key,min:String(min),max:String(max),step:String(step),required:true,value:String((custom||defaults())[key])});
      lab.append(input);group.append(lab);
    });
    const status=document.createElement('p');status.setAttribute('role','status');status.className='scenario-status';
    const describe=()=>{status.textContent=custom?'Custom assumptions applied. Shared with the estimator and energy dashboard.':'Project defaults. An uploaded vehicle spec sheet is used by the estimator until you apply an override.'};describe();
    const buttons=document.createElement('div');buttons.className='scenario-actions';
    const apply=document.createElement('button');apply.type='submit';apply.textContent='Apply assumptions';
    const reset=document.createElement('button');reset.type='button';reset.textContent='Reset to project defaults';
    reset.onclick=()=>{set(null);fields.forEach(([k])=>{form.elements[k].value=defaults()[k]});describe()};
    form.onsubmit=e=>{e.preventDefault();try{set(Object.fromEntries(new FormData(form)));describe()}catch(err){status.textContent=err.message}};
    form.addEventListener('input',()=>{status.textContent='Unapplied changes. Select Apply assumptions to update results.'});
    buttons.append(apply,reset);form.append(buttons,status);
    const explanation=document.createElement('p');explanation.className='scenario-help';
    explanation.textContent='Prices affect cost only. Passenger load, mass and temperature affect the physics-based energy estimate. Battery, consumption and charger settings affect estimated charging time. Recorded charging times on the Energy page remain unchanged. The two efficiency defaults come from the existing charging and energy calculations.';
    form.append(explanation);details.append(form);host.append(details);
  }
  if(typeof document!=='undefined')document.addEventListener('DOMContentLoaded',mount);
})(typeof window!=='undefined'?window:globalThis);
