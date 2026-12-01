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
const font='Arial',serif='Georgia',ink='#102E4A',blue='#1D4F91',columbia='#B9D9EB',muted='#53677A',paper='#FCFDFE',pale='#EDF5FA';
function text(slide,value,left,top,width,height,size=26,color=ink,bold=false,family=font,alignment='left'){
 const shape=slide.shapes.add({geometry:'textbox',position:{left,top,width,height},fill:'none',line:{fill:'none',width:0}});
 shape.text=value;shape.text.style={typeface:family,fontSize:size,color,bold,alignment};return shape;
}
function section(s){
 if(s.appendix)return 'APPENDIX / METHODS AND EVIDENCE';
 if(s.number<=3)return '01 / PAPER AND REPLICATION';
 if(s.number<=5)return '02 / DATA AND EXTENSION DESIGN';
 if(s.number<=7)return '03 / EMPIRICAL RESULTS';
 if(s.number<=9)return '04 / EXECUTION AND LIMITATIONS';
 return '05 / CONCLUSIONS';
}
function footer(slide,s){
 text(slide,'COLUMBIA ENGINEERING     IEOR E4576',72,666,490,25,12,muted);
 text(slide,s.appendix?s.number:String(s.number).padStart(2,'0'),1130,660,75,30,18,blue,false,serif,'right');
}
function table(slide,s,left,top,width,height){
 const values=[s.table.headers,...s.table.rows],cols=values[0].length;
 const proportions=cols===5?[.25,.195,.195,.14,.22]:cols===3?[.42,.29,.29]:[.25,.25,.25,.25];
 const t=slide.tables.add({rows:values.length,columns:cols,left,top,width,height,columnWidths:proportions.map(v=>v*width),values});
 t.borders.assign({fill:'#FFFFFF',width:0});
 for(let row=0;row<values.length;row++)for(let col=0;col<cols;col++){
  const cell=t.getCell(row,col);
  cell.fill=row===0?columbia:row%2===0?pale:paper;
  cell.text.style={typeface:font,fontSize:row===0?18:22,color:row===0?ink:col===0?blue:ink,bold:row===0||col===0,alignment:col===0?'left':'right'};
 }
 return t;
}
for(const s of [...data.slides,...(data.appendix||[])]){
 const slide=presentation.slides.add();const cover=s.kind==='cover',closing=s.number===10&&!s.appendix;
 slide.background.fill=cover||closing?columbia:paper;
 if(cover){
  const c=data.cover;
  text(slide,'COLUMBIA UNIVERSITY',76,52,720,40,22,ink,false,serif);
  text(slide,'COLUMBIA ENGINEERING',77,96,700,28,14,blue,true);
  text(slide,'IEOR E4576 / FINAL PROJECT',840,62,355,35,16,blue,false,font,'right');
  text(slide,'Momentum Has',72,168,1120,104,84,ink,false,serif);
  text(slide,'Its Moments',72,263,1120,104,84,ink,false,serif);
  text(slide,c.project_subtitle,77,391,1100,48,28,ink);
  text(slide,c.paper_authors+' (2015)',77,456,1100,35,22,blue);
  text(slide,c.paper_citation,77,495,1100,32,19,muted);
  data.team.forEach((member,i)=>{
   text(slide,member.name,77+i*385,591,350,42,27,ink,false,serif);
   text(slide,member.uni,78+i*385,637,350,29,18,blue);
  });
 }else{
  text(slide,section(s),74,46,1070,28,14,blue,true);
  const titleSize=s.title.length>64?39:44;
  text(slide,s.title,70,99,1140,112,titleSize,ink,false,serif);
  if(s.chart){
   text(slide,s.body[0],74,212,1120,48,21,muted);
   table(slide,s,505,291,700,270);
   slide.charts.add('bar',{position:{left:68,top:284,width:405,height:278},categories:s.chart.categories,
    series:[{name:'Net Sharpe (rf=0)',values:s.chart.values.map(v=>Number(v.toFixed(6))),fill:blue}],hasLegend:false,
    dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.000',textStyle:{typeface:font,fontSize:18,color:ink}},
    xAxis:{textStyle:{typeface:font,fontSize:16,color:ink}},yAxis:{textStyle:{typeface:font,fontSize:14,color:muted}}});
   text(slide,s.body[1],74,588,1110,52,24,blue);
  }else if(s.table){
   table(slide,s,74,241,1130,Math.min(276,(s.table.rows.length+1)*56));
   const lines=s.body.length;
   let y=lines>3?535:539;
   s.body.forEach((body,i)=>{
    text(slide,body,76,y,1118,lines>3?25:37,lines>3?18:20,i===0?blue:muted,i===0);y+=lines>3?28:40;
   });
  }else{
   const maxY=s.formula?492:624;
   const step=(maxY-238)/s.body.length;
   s.body.forEach((body,i)=>{
    text(slide,String(i+1).padStart(2,'0'),77,237+i*step,65,45,25,blue,false,serif);
    text(slide,body,162,238+i*step,1030,Math.min(step-11,90),26,ink);
   });
   if(s.formula){
    text(slide,'RISK ESTIMATE AND NEXT-MONTH POSITION',77,535,1080,30,14,blue,true);
    text(slide,s.formula,77,578,1110,58,23,ink);
   }
  }
  footer(slide,s);
 }
 slide.speakerNotes.text=`${s.speaker} · ${s.appendix?'not in timed talk':s.seconds+' seconds'}\n\n${s.notes}\n\n${s.source}\n\nReferences:\n${Object.entries(data.references||{}).map(([k,v])=>k+": "+v).join("\n")}\n\nDesign: Columbia Blue #B9D9EB; https://visualidentity.columbia.edu/content/color`;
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
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...[...data.slides,...(data.appendix||[])].flatMap((s,i)=>s.table?['--require-native-table-slide',String(i+1)]:[])],
  explicitTotalSlideCount:data.slides.length+(data.appendix||[]).length,
  requiredNativeTableOwnerSlides:[...data.slides,...(data.appendix||[])].flatMap((s,i)=>s.table?[i+1]:[]),
  requiredNativeChartOwnerSlides:[...data.slides,...(data.appendix||[])].flatMap((s,i)=>s.chart?[i+1]:[]),
  fontPolicy:{basis:'design',families:[font,serif]},verifyArtifactToolImport:true,
  materializeLiteralChartWorkbooks:true,receiptPath:path.join(buildDir,'validation-'+Date.now()+'.json')});
 await fs.copyFile(finalPath,path.join(root,'report/presentation.pptx'));

}else await fs.copyFile(candidate,path.join(root,'report/presentation.pptx'));
console.log('Exported editable report/presentation.pptx');
