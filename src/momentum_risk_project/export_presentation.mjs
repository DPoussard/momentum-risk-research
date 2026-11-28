/** Editable PowerPoint companion to the reproducible HTML deck.
 * Requires @oai/artifact-tool; use ARTIFACT_TOOL_ENTRY when it is not installed
 * in the normal Node module path. Numerical evidence is always built by Python.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const root=path.resolve(process.argv[2]||'.');
const lib=process.env.ARTIFACT_TOOL_ENTRY?await import(pathToFileURL(process.env.ARTIFACT_TOOL_ENTRY).href):await import('@oai/artifact-tool');
const {Presentation,PresentationFile}=lib;
const data=JSON.parse(await fs.readFile(path.join(root,'report/deck_data.json'),'utf8'));
const presentation=Presentation.create({slideSize:{width:1280,height:720}});
const font='Arial',ink='#132c43',muted='#566a79',green='#00856d';
function text(slide,value,left,top,width,height,size=26,color=ink,bold=false){
 const s=slide.shapes.add({geometry:'textbox',position:{left,top,width,height},fill:'none',line:{fill:'none',width:0}});
 s.text=value;s.text.style={fontFamily:font,fontSize:size,color,bold};return s;
}
for(const s of data.slides){
 const slide=presentation.slides.add();const cover=s.kind==='cover';slide.background.fill=cover?ink:'#f7f8f5';
 text(slide,'IEOR E4576 · FINAL PROJECT',64,42,1050,35,17,cover?'#8ae0bb':green,true);
 text(slide,s.title,64,cover?130:100,1140,cover?150:105,cover?72:46,cover?'#ffffff':ink,true);
 const has=Boolean(s.table),bodyW=has?475:1135;
 let y=cover?300:225;
 for(const body of s.body){
  const h=cover?72:Math.max(64,Math.ceil(body.length/(bodyW/(25*.54)))*32+10);text(slide,body,64,y,bodyW,h,cover?30:25,cover?'#deebe8':ink);y+=h+12;
 }
 if(s.formula)text(slide,s.formula,64,565,1130,72,23,green);
 if(s.chart){
  slide.charts.add('bar',{position:{left:64,top:425,width:465,height:185},categories:s.chart.categories,
   series:[{name:'Net Sharpe (rf=0)',values:s.chart.values.map(v=>Number(v.toFixed(6))),fill:green}],hasLegend:false,
   dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.000'},xAxis:{textStyle:{fontFamily:font,fontSize:15}},yAxis:{textStyle:{fontFamily:font,fontSize:14}}});
 }
 if(s.table){
  const values=[s.table.headers,...s.table.rows],cols=values[0].length;
  const table=slide.tables.add({rows:values.length,columns:cols,left:580,top:235,width:635,height:Math.min(330,values.length*58),columnWidths:cols===5?[158,118,118,101,140]:cols===3?[230,202,203]:undefined,values});
  for(let r=0;r<values.length;r++)for(let c=0;c<cols;c++){
   const cell=table.getCell(r,c);cell.text.style={fontFamily:font,fontSize:r===0?18:21,color:r===0?muted:ink,bold:r===0||c===0};
   cell.fill=r===0?'#eaf0ec':'#f7f8f5';
  }
 }
 text(slide,cover?data.team.map(t=>`${t.name} (${t.uni})`).join(' · '):'Source: repo evidence.json · see report/deck_data.json for numerical provenance',64,cover?625:663,1050,35,cover?21:14,cover?'#bdd1cf':muted);
 text(slide,`${s.number} / 10`,1130,663,85,30,17,cover?'#bdd1cf':muted);
 slide.speakerNotes.text=`${s.speaker} · ${s.seconds} seconds\n\n${s.notes}\n\n${s.source}`;
}
const buildDir=process.env.PRESENTATION_BUILD_DIR||path.join(root,'data/interim/presentation_build');await fs.mkdir(buildDir,{recursive:true});
for(const [i,slide] of presentation.slides.items.entries()){
 const png=await presentation.export({slide,format:'png',scale:1});
 await fs.writeFile(path.join(buildDir,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
const candidate=path.join(buildDir,'candidate.pptx');await(await PresentationFile.exportPptx(presentation)).save(candidate);
if(process.env.PRESENTATION_SKILL_DIR){
 const skill=process.env.PRESENTATION_SKILL_DIR;
 const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
 const finalPath=path.join(root,'data/interim/presentation_exports',String(Date.now()),'presentation.pptx');await fs.mkdir(path.dirname(finalPath),{recursive:true});
 await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath,
  pythonExecutable:process.env.PRESENTATION_PYTHON,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit'],
  fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,
  materializeLiteralChartWorkbooks:true,receiptPath:path.join(buildDir,'validation-'+Date.now()+'.json')});
 await fs.copyFile(finalPath,path.join(root,'report/presentation.pptx'));

}else await fs.copyFile(candidate,path.join(root,'report/presentation.pptx'));
console.log('Exported editable report/presentation.pptx');
