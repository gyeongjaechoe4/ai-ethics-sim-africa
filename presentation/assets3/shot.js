const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();
for(const [f,w,h] of [['ins1',1011,1899],['bias',993,1899],['weights',1704,720],['limits',993,1899]]){const p=await b.newPage({viewport:{width:w,height:h},deviceScaleFactor:1});
await p.goto('file:///tmp/cards/'+f+'.html');await p.waitForTimeout(500);await p.screenshot({path:'/tmp/cards/'+f+'.png'});}
await b.close();})();
