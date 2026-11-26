/* Render a local report artifact headlessly; no user browser/session access. */
const fs=require('node:fs'),path=require('node:path');
const {pathToFileURL,fileURLToPath}=require('node:url');
const root=path.resolve(__dirname,'../..');
const runtime=JSON.parse(fs.readFileSync(path.join(__dirname,'DELIVERY_RUNTIME.json'),'utf8'));
const {chromium}=require(require.resolve('playwright',{paths:[runtime.node_packages]}));
const target=path.resolve(process.argv[2]||path.join(root,'output/research_sprint_20261125_20h/完整研究项目.html'));
const out=path.dirname(target);
const chrome=['C:/Program Files/Google/Chrome/Application/chrome.exe','C:/Program Files (x86)/Google/Chrome/Application/chrome.exe'].find(fs.existsSync);
if(!chrome||!fs.existsSync(target))throw Error('Installed browser / completed local report unavailable');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:chrome});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:1});
  const errors=[],external=[];
  page.on('pageerror',e=>errors.push(String(e)));page.on('request',r=>{if(/^https?:/i.test(r.url()))external.push(r.url());});
  await page.goto(pathToFileURL(target).href,{waitUntil:'load'});
  await page.addStyleTag({content:'html{scroll-behavior:auto!important}*{animation:none!important;transition:none!important}'});
  await page.evaluate(async()=>{await document.fonts.ready;await Promise.all([...document.querySelectorAll('figure img')].map(async im=>{im.loading='eager';await im.decode();}));});
  const images=await page.locator('figure img').evaluateAll(xs=>xs.map(im=>({loaded:im.complete&&im.naturalWidth>0,embedded:im.src.startsWith('data:'),alt:im.alt})));
  const brokenAnchors=await page.evaluate(()=>[...document.querySelectorAll('a[href^="#"]')].map(a=>a.hash.slice(1)).filter(id=>!document.getElementById(id)));
  const links=await page.locator('a[href]').evaluateAll(xs=>xs.map(a=>a.getAttribute('href')));const missing=[];
  for(const href of links){if(!href||/^(https?:|mailto:|data:|javascript:|#)/i.test(href))continue;const u=new URL(href,pathToFileURL(target));if(u.protocol==='file:'&&!fs.existsSync(fileURLToPath(u)))missing.push(href);}
  const layouts=[];
  for(const width of [320,390,768,1440]){await page.setViewportSize({width,height:1000});layouts.push(await page.evaluate(()=>({width:innerWidth,documentWidth:document.documentElement.scrollWidth,bodyWidth:document.body.scrollWidth,bodyBounds:document.body.getBoundingClientRect().toJSON(),overflow:document.documentElement.scrollWidth>innerWidth+1,overflowElements:[...document.querySelectorAll('body *')].filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&(e.scrollWidth>e.clientWidth+1)&&getComputedStyle(e).overflowX==='visible'&&!e.closest('nav,.table-wrap');}).slice(0,12).map(e=>({tag:e.tagName,id:e.id,class:e.className,right:e.getBoundingClientRect().right,text:e.textContent.slice(0,80)}))})));}
  await page.setViewportSize({width:1440,height:1000});await page.screenshot({path:path.join(out,'QA_report_desktop.png')});
  await page.locator('#results').evaluate(el=>el.scrollIntoView());await page.screenshot({path:path.join(out,'QA_report_results.png')});
  await page.locator('#storm-search').locator('xpath=..').locator('summary').click();
  const total=await page.locator('#storm-table tbody tr').count();const first=await page.locator('#storm-table tbody tr').first().locator('td').first().textContent();
  await page.locator('#storm-search').fill(first.trim());const matching=await page.locator('#storm-table tbody tr:not([hidden])').count();
  await page.locator('#storm-search').fill('NO_SUCH_STORM');const absent=await page.locator('#storm-table tbody tr:not([hidden])').count();await page.locator('#storm-search').fill('');
  await page.locator('figure img').first().click();const zoomOpened=await page.locator('#zoom').evaluate(el=>el.open);await page.locator('#close-zoom').click();const zoomClosed=!(await page.locator('#zoom').evaluate(el=>el.open));
  await page.setViewportSize({width:390,height:844});await page.evaluate(()=>scrollTo(0,0));await page.screenshot({path:path.join(out,'QA_report_mobile.png')});
  await page.locator('#results').evaluate(el=>el.scrollIntoView());await page.screenshot({path:path.join(out,'QA_report_mobile_results.png')});
  const radialCount=await page.locator('#radial-storm option').count();
  await page.locator('#radial-storm').selectOption(String(radialCount-1));await page.locator('#radial-scale').selectOption('fixed');
  const radial={storms:radialCount,charts:await page.locator('#radial-charts svg').count(),summary:await page.locator('#radial-summary').textContent(),fixedScaleHas100:await page.locator('#radial-charts').textContent().then(t=>t.includes('100%'))};
  await page.setViewportSize({width:1440,height:1000});await page.locator('#radial').evaluate(el=>el.scrollIntoView());await page.screenshot({path:path.join(out,'QA_report_radial.png')});
  await page.locator('#radial-storm').selectOption('0');await page.locator('#radial-scale').selectOption('auto');
  const result={status:'PASS',target,report_sha256:require('crypto').createHash('sha256').update(fs.readFileSync(target)).digest('hex'),headlessLocalArtifact:true,images,brokenAnchors,missingLocalLinks:missing,layouts,scriptErrors:errors,externalRuntimeRequests:external,filter:{total,matching,absent},zoomOpened,zoomClosed,radial};
  if(images.some(i=>!i.loaded||!i.embedded)||brokenAnchors.length||missing.length||layouts.some(x=>x.overflow)||errors.length||external.length||matching!==1||absent!==0||!zoomOpened||!zoomClosed||radialCount!==total||radial.charts!==4||!radial.fixedScaleHas100)result.status='FAIL';
  fs.writeFileSync(path.join(out,'HTML_QA.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));if(result.status!=='PASS')process.exitCode=1;
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
