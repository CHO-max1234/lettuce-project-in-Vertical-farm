const fs=require('node:fs/promises');
const path=require('node:path');
const {createRequire}=require('node:module');
const req=createRequire('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1104-2876-0_26.1104.2876.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/package.json');
const {chromium}=req('playwright');
const root='D:/Googledrive/양상추 분류모델/practice code_for github/figures';
const out=path.join(process.env.FIGURE_FINAL_WORK || path.resolve(__dirname,'../work'),'2');
async function main(){
 await fs.mkdir(out,{recursive:true});
 const xml=await fs.readFile(path.join(root,'figures2_v2.drawio'),'utf8');
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:892,height:572},deviceScaleFactor:6});
  page.on('pageerror',e=>console.log('PAGEERROR',String(e)));
  await page.setContent('<html><head><style>body{margin:0;background:white}#graph{position:absolute;left:0;top:0;width:892px;height:572px}</style></head><body><div id="graph"></div></body></html>');
  await page.evaluate(()=>{window.mxLoadResources=false;window.mxLoadStylesheets=false;window.mxLanguage='en';window.mxBasePath='.';});
  await page.addScriptTag({path:path.join(__dirname,'viewer-static.min.js')});
  console.log(await page.evaluate(()=>({Graph:typeof Graph,mxGraph:typeof mxGraph,mxCodec:typeof mxCodec})));
  const geometry=await page.evaluate(xml=>{
   const doc=mxUtils.parseXml(xml);const model=doc.getElementsByTagName('mxGraphModel')[0];
   const g=new Graph(document.getElementById('graph'));g.setEnabled(false);g.setHtmlLabels(true);g.foldingEnabled=false;
   new mxCodec(doc).decode(model,g.getModel());
   g.view.setTranslate(-10,-100);g.refresh();window.__figureGraph=g;
   return {bounds:g.getGraphBounds(),text:document.getElementById('graph').innerText};
  },xml);
  await page.evaluate(()=>document.fonts.ready);
  await page.screenshot({path:path.join(out,'Figure 2_native.png')});
  await page.pdf({path:path.join(out,'Figure 2_design.pdf'),width:'892px',height:'572px',printBackground:true,margin:{top:0,left:0,bottom:0,right:0}});
  await fs.writeFile(path.join(out,'native_render.json'),JSON.stringify(geometry,null,2));
  console.log(JSON.stringify(geometry));
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exit(1)});
