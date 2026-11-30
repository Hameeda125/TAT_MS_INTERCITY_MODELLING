const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const code = fs.readFileSync('dashboard/live-update.js', 'utf8');
async function scenario(page, upload) {
  let hash = 'a'.repeat(64), timer, replaced, banner;
  const listeners = {};
  const document = {hidden:false, addEventListener:(n,f)=>listeners[n]=f,
    getElementById:()=>banner, createElement:()=>({style:{},setAttribute(){},append(){}}),
    body:{append:b=>banner=b}};
  const location = {href:'https://example.test/'+page, pathname:'/'+page, replace:u=>replaced=String(u)};
  vm.runInNewContext(code, {document,location,URL,Date,
    fetch:async()=>({ok:true,json:async()=>({version:hash})}),
    setInterval:f=>timer=f});
  await new Promise(setImmediate);
  if(upload) listeners.change({target:{type:'file'}});
  hash = 'b'.repeat(64); await timer();
  return {replaced,banner};
}
(async()=>{
  assert.match((await scenario('energy.html',false)).replaced,/v=bbbbbbbbbbbb/);
  assert.ok((await scenario('estimator.html',false)).banner);
  const uploaded=await scenario('energy.html',true);
  assert.ok(uploaded.banner); assert.equal(uploaded.replaced,undefined);
  console.log('PASS: automatic data refresh and protection of uploaded trips');
})().catch(e=>{console.error(e);process.exit(1)});
