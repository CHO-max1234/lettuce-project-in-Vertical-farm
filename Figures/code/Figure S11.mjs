/** Re-capture FigS11's Bed45 B6 example from the existing English website.
 * Requires Node.js and Playwright; uses only a loopback HTTP server.
 * Captures panel A (observation + timeline) and B (environment), preserving screenshot aspect ratios.
 * Converts geometry to mm/mm2/mm3 in the capture DOM only; EC retains mS/cm.
 * The original manuscript viewport/cropping is unknown; this is a new capture.
 */
import fs from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath,pathToFileURL} from 'node:url';

const DEFAULT_SITE = 'D:/Googledrive/양상추 분류모델/practice code/파이프라인 시각화 구현 테스트/GPT_260926/web_en/dist';
const DEFAULT_OUTPUT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'reproduced');
const VIEWPORT = {width:1200,height:1000};
const DEVICE_SCALE_FACTOR = 4;
// Applied to the capture page only. Source website files and values are untouched.
const PRINT_CSS = `
 .section-wrap{padding-left:16px;padding-right:16px}
 .explorer-grid{grid-template-columns:minmax(0,1fr);gap:12px}
 .date-rail{display:none}
 .camera-panel,.specimen-photo,.result-panel,.chart-card,.metric-card,.qc-card{padding:16px}
 .date-rail{max-height:none;min-height:0;padding:12px 5px}
 .date-chip{font-size:14px;padding:9px 4px}
 .rail-head{padding:4px 3px 12px;letter-spacing:0;font-size:12px}
 .rail-head strong{font-size:14px}
 .rail-foot{font-size:12px;padding:9px 2px}
 .panel-topline{margin-bottom:10px}
 .panel-topline h3{font-size:23px}
 .micro-label{font-size:13px;letter-spacing:.1em}
 .quiet-badge,.status-chip{font-size:13px;white-space:normal}
 .camera-tabs button{font-size:15px;padding:8px 12px}
 #camera-tabs,.photo-note,#slot-list{display:none}
 .photo-switches{display:none}
 .photo-note,.specimen-foot{font-size:14px;line-height:1.4}
 .photo-controls{font-size:13px}.glass-button{font-size:12px}
 .slot-chip{font-size:14px}
 .specimen-grid{grid-template-columns:minmax(240px,.72fr) minmax(0,1.28fr);gap:12px;margin-top:12px}
 .specimen-photo,.result-panel{min-height:0}
 .crop-stage{height:170px}.crop-stage canvas{object-fit:contain}
 .result-main{gap:10px 14px}
 .result-number span,.stage-label span,.harvest-row span,.harvest-date span{font-size:15px}
 .result-number small,.harvest-date small,.stage-probs,.stage-note{font-size:13px;line-height:1.4}
 .result-number strong{font-size:38px;margin-top:10px}
 .harvest-row strong{font-size:23px}.harvest-date strong{font-size:17px}
 .harvest-row,.harvest-date{padding:10px 0 6px}
 .result-bottom{display:none}
 #timeline,#environment{padding-top:20px;padding-bottom:0}
 .section-heading{margin-bottom:12px;gap:10px}
 .section-heading h2{font-size:30px;margin-bottom:6px}
 .section-heading p:not(.eyebrow){font-size:15px;line-height:1.35}
 .section-heading .eyebrow{font-size:13px;margin-bottom:7px}
 .timeline-grid{grid-template-columns:minmax(0,1.6fr) minmax(310px,.85fr);gap:12px}
 .chart-top{display:block}.chart-top h3{font-size:21px}
 .chart-controls{display:none}
 .chart-top p,.chart-controls label,.chart-controls select{font-size:14px}
 .chart-canvas{height:190px;margin-top:10px}
 .chart-canvas .axis-label{font-size:18px}
 .chart-legend{font-size:14px;gap:10px}
 .chart-disclaimer{font-size:13px;line-height:1.3;margin-top:10px}
 .timeline-aside{display:block}
 .qc-card{display:none}.metric-card{height:100%}
 .metric-card h3,.qc-card h3{font-size:20px;margin-bottom:10px}
 .metric-card dt,.metric-card dd{font-size:14px;line-height:1.4}
 .metric-card dl>div{padding:10px 0}
 .qc-card #qc-summary,.qc-card #qc-summary>p:first-child{font-size:14px;line-height:1.35}
 .qc-card .qc-tag{font-size:13px}
 .environment-grid{gap:12px}.environment-card{padding:16px}
 .environment-card>span{font-size:19px;line-height:1.3}
 .environment-card>strong{font-size:19px;line-height:1.3;letter-spacing:0;margin:8px 0 4px}
 .environment-card svg{height:65px}
 .environment-note{font-size:12px;margin:8px 0 4px}
 .figure-qc-strip{border-top:1px solid #ecf0ea;margin-top:8px;padding-top:10px;font-size:13px;color:#52715c}
 .figure-qc-strip strong{display:block;margin-bottom:6px}
 .figure-qc-strip .qc-tag{display:inline-block;padding:3px 6px;margin:2px;background:#f8e8cc;color:#9f6429;border-radius:5px;font-size:12px;font-weight:800}
 #figure-panel-a,#figure-panel-b{width:1200px;background:var(--cream)}
 #figure-panel-a>.explorer-grid{margin:0 16px;width:1168px}
`;
const getArg = (name,fallback)=>{const i=process.argv.indexOf(name);return i<0?fallback:process.argv[i+1];};
const site = path.resolve(getArg('--site',DEFAULT_SITE));
const outputDir = path.resolve(getArg('--output-dir',DEFAULT_OUTPUT));
const sha = b=>crypto.createHash('sha256').update(b).digest('hex');
let playwright;
try {playwright = await import('playwright');}
catch(error) {
  if(!process.env.FIGURE_PLAYWRIGHT_MODULE) throw new Error('Install playwright, or set FIGURE_PLAYWRIGHT_MODULE to an existing Playwright index.mjs');
  playwright = await import(pathToFileURL(process.env.FIGURE_PLAYWRIGHT_MODULE).href);
}
await fs.mkdir(outputDir,{recursive:true});
const output = path.join(outputDir,'Figure S11.png');
try {await fs.access(output);throw new Error('Output exists: choose another --output-dir');}
catch(error) {if(error.code!=='ENOENT')throw error;}
const sourceFiles=['index.html','app.js','styles.css','bed45_manifest.json'];
const sourceHashes=Object.fromEntries(await Promise.all(sourceFiles.map(async n=>[n,sha(await fs.readFile(path.join(site,n)))])));
const types={'.html':'text/html','.js':'text/javascript','.css':'text/css','.json':'application/json','.png':'image/png','.jpg':'image/jpeg','.webp':'image/webp','.svg':'image/svg+xml'};
const server=http.createServer(async(req,res)=>{
  try {
    const rel=decodeURIComponent(new URL(req.url,'http://localhost').pathname).replace(/^\/+/, '')||'index.html';
    const target=path.resolve(site,rel);
    if(!target.startsWith(site+path.sep)){res.writeHead(403);res.end();return;}
    const bytes=await fs.readFile(target);res.writeHead(200,{'content-type':types[path.extname(target)]||'application/octet-stream'});res.end(bytes);
  } catch {res.writeHead(404);res.end();}
});
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
let browser;
try {
  browser=await playwright.chromium.launch({headless:true,...(process.env.FIGURE_BROWSER_EXECUTABLE?{executablePath:process.env.FIGURE_BROWSER_EXECUTABLE}:{})});
  const page=await browser.newPage({viewport:VIEWPORT,deviceScaleFactor:DEVICE_SCALE_FACTOR});
  const errors=[];page.on('pageerror',error=>errors.push(String(error)));
  await page.goto(`http://127.0.0.1:${server.address().port}/`,{waitUntil:'networkidle'});
  await page.waitForFunction(()=>document.getElementById('status-live').textContent.includes('loaded'));
  await page.addStyleTag({content:PRINT_CSS});
  await page.locator('#date-list button[aria-label="May 4, 2026"]').evaluate(button=>button.click());
  await page.waitForFunction(()=>document.getElementById('weight-value')?.textContent.includes('138.7'));
  await page.waitForFunction(()=>document.getElementById('main-photo').complete&&document.getElementById('main-photo').naturalWidth>0&&document.getElementById('crop-empty').hidden);
  await page.evaluate(()=>document.fonts.ready);
  const state=await page.evaluate(()=>({date:document.getElementById('selected-date-short').textContent,weight:document.getElementById('weight-value').textContent,slot:document.getElementById('plant-photo-title').textContent,result:document.getElementById('result-bottom').textContent,stage:document.getElementById('stage-value')?.textContent,harvest:document.getElementById('harvest-value').textContent,environment:['env-temp-value','env-vpd-value','env-ec-value'].map(id=>document.getElementById(id)?.textContent)}));

  const selectedCropDisplay=await page.evaluate(async()=>{
    const original=document.getElementById('trace-crop');
    await original.decode();
    const fitted=new Image();fitted.id='figure-model-crop';fitted.src=original.currentSrc;
    fitted.alt='Same selected model-input crop, fitted without clipping';await fitted.decode();
    fitted.style.cssText='position:absolute;inset:0;width:100%;height:100%;object-fit:contain';
    const canvas=document.getElementById('crop-canvas');canvas.style.visibility='hidden';canvas.parentElement.append(fitted);
    return {asset:original.currentSrc,nativeWidth:fitted.naturalWidth,nativeHeight:fitted.naturalHeight};
  });
  const before=await page.evaluate(()=>({metrics:[...document.querySelectorAll('#metrics-list dd')].map(n=>n.textContent),axis:[...document.querySelectorAll('#area-svg text.axis-label[x="47"]')].map(n=>n.textContent),chartPaths:[...document.querySelectorAll('#area-svg path')].map(n=>n.getAttribute('d'))}));
  const conversion=await page.evaluate(()=>{
    const nf=new Intl.NumberFormat('en-US',{maximumFractionDigits:3}),changes=[];
    const convert=text=>{
      let s=text.replace(/mS\/cm/g,'__EC_UNIT__');
      s=s.replace(/(-?\d[\d,]*(?:\.\d+)?)\s*cm([²³]?)(?![A-Za-z])/g,(_,value,power)=>{
        const factor=power==='²'?100:power==='³'?1000:10;
        return nf.format(Number(value.replaceAll(',',''))*factor)+' mm'+power;
      });
      return s.replace(/\bcm²/g,'mm²').replace(/\bcm³/g,'mm³').replace(/\bcm\b/g,'mm').replaceAll('__EC_UNIT__','mS/cm');
    };
    for(const selector of ['.explorer-grid','#timeline','#environment']){
      const w=document.createTreeWalker(document.querySelector(selector),NodeFilter.SHOW_TEXT);let n;
      while(n=w.nextNode()){const old=n.nodeValue,updated=convert(old);if(old!==updated){changes.push({before:old,after:updated});n.nodeValue=updated;}}
    }
    for(const n of document.querySelectorAll('#area-svg text.axis-label[x="47"]')){
      const old=n.textContent;n.textContent=nf.format(Number(old.replaceAll(',',''))*100);changes.push({axis:true,before:old,after:n.textContent});
    }
    const strip=document.createElement('div');strip.className='figure-qc-strip';
    const title=document.createElement('strong');title.textContent='Growth QC';strip.append(title);
    for(const tag of document.querySelectorAll('#qc-summary .qc-tag'))strip.append(tag.cloneNode(true));
    document.querySelector('.metric-card').append(strip);
    const A=document.createElement('div');A.id='figure-panel-a';A.append(document.querySelector('.explorer-grid'),document.getElementById('timeline'));
    const B=document.createElement('div');B.id='figure-panel-b';B.append(document.getElementById('environment'));
    document.body.prepend(A,B);
    return {changes,qcTags:[...strip.querySelectorAll('.qc-tag')].map(n=>n.textContent)};
  });
  const after=await page.evaluate(()=>({metrics:[...document.querySelectorAll('#metrics-list dd')].map(n=>n.textContent),axis:[...document.querySelectorAll('#area-svg text.axis-label[x="47"]')].map(n=>n.textContent),chartPaths:[...document.querySelectorAll('#area-svg path')].map(n=>n.getAttribute('d')),weight:document.getElementById('weight-value').textContent,stage:document.getElementById('stage-value').textContent,harvest:document.getElementById('harvest-value').textContent,ec:document.getElementById('env-ec-value').textContent,environmentFonts:[...document.querySelectorAll('.environment-card')].map(n=>({label:getComputedStyle(n.querySelector('span')).fontSize,value:getComputedStyle(n.querySelector('strong')).fontSize})),remainingCm:[...document.querySelectorAll('#figure-panel-a,#figure-panel-b')].flatMap(root=>{const w=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);let n;const out=[];while(n=w.nextNode())if(/\bcm[²³]?/.test(n.nodeValue.replaceAll('mS/cm','')))out.push(n.nodeValue);return out;})}));
  if(JSON.stringify(before.chartPaths)!==JSON.stringify(after.chartPaths))throw new Error('Chart geometry changed');
  for(const name of ['weight','stage','harvest'])if(state[name]!==after[name])throw new Error('Model result changed: '+name);
  if(after.ec!=='2.3 mS/cm'||after.remainingCm.length)throw new Error('Unit validation failed');
  if(!after.environmentFonts.every(n=>n.label===n.value))throw new Error('Environment value size must match the label');
  const captures=[];
  for(const [label,selector] of [['A','#figure-panel-a'],['B','#figure-panel-b']]){
    const element=page.locator(selector),bytes=await element.screenshot({animations:'disabled'});
    const bounds=await element.boundingBox();captures.push({label,selector,bytes,bounds});
    await fs.writeFile(path.join(outputDir,`Figure S11_${label}.png`),bytes);
  }
  if(errors.length)throw new Error(errors.join('\n'));
  const width=1256;
  await page.setViewportSize({width,height:1000});
  await page.setContent(`<html><head><style>body{margin:0;background:white}.panel{position:relative;padding-left:56px}.panel+.panel{margin-top:12px}.letter{position:absolute;left:6px;top:0;font-family:'Times New Roman';font-size:32px;line-height:38px;font-weight:700}img{display:block;width:1200px;height:auto}</style></head><body>${captures.map(c=>`<section class="panel"><span class="letter">(${c.label})</span><img src="data:image/png;base64,${c.bytes.toString('base64')}"></section>`).join('')}</body></html>`);
  await page.locator('img').evaluateAll(images=>Promise.all(images.map(n=>n.decode())));
  await page.evaluate(()=>document.fonts.ready);
  const geometry=await page.evaluate(()=>({width:document.documentElement.scrollWidth,height:document.documentElement.scrollHeight,labels:[...document.querySelectorAll('.letter')].map(n=>({text:n.textContent,font:getComputedStyle(n).fontFamily,size:getComputedStyle(n).fontSize})),images:[...document.images].map(n=>({nativeWidth:n.naturalWidth,nativeHeight:n.naturalHeight,displayWidth:n.getBoundingClientRect().width,displayHeight:n.getBoundingClientRect().height}))}));
  if(!geometry.images.every(n=>Math.abs(n.nativeWidth/n.nativeHeight-n.displayWidth/n.displayHeight)<1e-6))throw new Error('Screenshot aspect ratio changed');
  await page.screenshot({path:output,fullPage:true,animations:'disabled'});
  for(const n of sourceFiles)if(sha(await fs.readFile(path.join(site,n)))!==sourceHashes[n])throw new Error('Source changed: '+n);
  const report={status:'TWO_PANEL_MM_CAPTURE_SOURCE_UNCHANGED',site,viewport:VIEWPORT,deviceScaleFactor:DEVICE_SCALE_FACTOR,printCss:PRINT_CSS,state,before,after,conversion,geometry,selectedCropDisplay,sourceHashes,panels:captures.map(({label,selector,bounds})=>({label,selector,bounds})),outputSha256:sha(await fs.readFile(output)),printWidthMm:160,printHeightMm:160*geometry.height/geometry.width,effectivePpiAt160mm:width*DEVICE_SCALE_FACTOR/(160/25.4),captureLayout:'A: observation plus timeline. B: facility environment. Geometry converted to mm; EC remains mS/cm. Long QC prose omitted, original QC status tags retained. Screenshots retain their native aspect ratios.',modelInference:false,pageErrors:errors};
  await fs.writeFile(path.join(outputDir,'FigS11.json'),JSON.stringify(report,null,2));
  console.log(JSON.stringify({status:report.status,after,geometry,panels:report.panels,printHeightMm:report.printHeightMm,outputSha256:report.outputSha256},null,2));
} finally {
  if(browser)await browser.close();
  await new Promise(resolve=>server.close(resolve));
}
