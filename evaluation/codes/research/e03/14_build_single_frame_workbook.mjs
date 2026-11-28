import fs from "node:fs/promises";
import path from "node:path";
import {createRequire} from "node:module";
import {pathToFileURL} from "node:url";

const [work, packageRoot] = process.argv.slice(2);
const require = createRequire(path.join(path.dirname(packageRoot), "e03-workbook.cjs"));
const api = await import(pathToFileURL(require.resolve("@oai/artifact-tool")).href);
const {Workbook, SpreadsheetFile} = api.default?.Workbook ? api.default : api;
const data = JSON.parse(await fs.readFile(path.join(work, "e03_scored.json"), "utf8"));
const filename = "E03_논문표_단일프레임_검수.xlsx";
const evidence = "06_단일프레임_근거";
const wb = Workbook.create();
const navy = "#183751";
const blue = "#286483";
const ink = "#223A50";
const pale = "#EDF4F9";
const font = {name:"Malgun Gothic", size:10, color:ink};
const cells = (sheet, range, values) => {sheet.getRange(range).values = values;};
const writes = (sheet, row, col, rows) => {
  sheet.getRangeByIndexes(row-1,col-1,rows.length,rows[0].length).values = rows;
};
const join = (sheet, row, columns, content, sets={}) => {
  const band = sheet.getRangeByIndexes(row-1,0,1,columns);
  band.merge();
  sheet.getRangeByIndexes(row-1,0,1,1).values = [[content]];
  band.format = {font, verticalAlignment:"center", wrapText:true, ...sets};
};
const value = (n,d,places=1) => Number.isInteger(d) && d>0
  ? n.toLocaleString("en-US")+"/"+d.toLocaleString("en-US")+" ("+(100*n/d).toFixed(places)+"%)"
  : "—";
const cycleNames = ["Cycle 1 · Main study","Cycle 2 · Field validation","Cycle 3 · Field validation"];
const commonHeader = {fill:navy, font:{...font,color:"#FFFFFF",bold:true}, 
  horizontalAlignment:"center",verticalAlignment:"center",wrapText:true,rowHeight:39};
const text = s => '"'+String(s).replaceAll('"','""')+'"';
const url = (target,caption) => "=HYPERLINK("+text(target.replaceAll("/","\\"))+","+text(caption)+")";

function sheet(name,widths,rows) {
  const s = wb.worksheets.add(name);
  s.showGridLines = false;
  const layout = s.getRangeByIndexes(0,0,rows,widths.length);
  layout.format = {font,verticalAlignment:"center",rowHeight:22};
  widths.forEach((w,i)=>{s.getRangeByIndexes(0,i,rows,1).format.columnWidthPx=w;});
  return s;
}

function heading(s,columns,title,description) {
  join(s,1,columns,title,{fill:navy,rowHeight:37,font:{...font,size:17,bold:true,color:"#FFFFFF"}});
  join(s,2,columns,description,{fill:pale,rowHeight:31,font:{...font,size:10,color:"#375671"}});
}

function table(s,headers,start,rows,height=25,centerStart=1) {
  writes(s,start,1,[headers]);
  s.getRangeByIndexes(start-1,0,1,headers.length).format = commonHeader;
  writes(s,start+1,1,rows);
  const body = s.getRangeByIndexes(start,0,rows.length,headers.length);
  body.format = {font,rowHeight:height,verticalAlignment:"center"};
  s.getRangeByIndexes(start,centerStart,rows.length,headers.length-centerStart).format.horizontalAlignment="center";
  for (let i=0;i<rows.length;i+=2) {
    s.getRangeByIndexes(start+i,0,1,headers.length).format.fill = pale;
  }
  s.getRangeByIndexes(start+rows.length-1,0,1,headers.length).format.borders.bottom =
    {style:"medium",color:"#9EB6C9"};
  s.freezePanes.freezeRows(start);
}

const p = sheet("1 논문용",[284,184,184,178,237],23);
heading(p,5,"Physical slot assignment and day-to-day leaf area anomalies across crop cycles",
  "E03 · 단일 프레임 검수   |   논문 Cycle 1·2·3 = 실제 2·3·4작기   |   CAM0–CAM2");
const paperHeaders = ["Crop cycle","Correct slot assignment ↑","Wrong slot assignment ↓","Unassigned ↓","Day-to-day leaf area anomaly rate ↓"];
const paperRows = data.paper.map(r=>[cycleNames[r.cycle-1],value(r.correct,r.N),value(r.wrong,r.N),
  value(r.unassigned,r.N),value(r.area_count,r.area_total,2)]);
table(p,paperHeaders,4,paperRows,32);
p.getRange("B5:B7").format.font = {...font,color:"#145B57",bold:true};
join(p,9,5,"Table notes",{fill:blue,rowHeight:25,font:{...font,color:"#FFFFFF",bold:true}});
join(p,10,5,"Slot outcomes use one visible plant in one frame as the unit. Counts are shown as n/N. N includes cases with an identifiable slot but ambiguous correspondence to a shared segmentation candidate.",{rowHeight:35});
join(p,11,5,"Cycle 1 uses the same 304 observations and 26 frames as stage C in E02. Each field validation cycle uses 45 frames (five beds × three dates × three cameras). The field sets were audited on the raw images.",{rowHeight:35});
const hold = data.paper.map(r=>value(r.match_hold,r.N)).join(", ");
join(p,12,5,"Ambiguous correspondence to a segmentation candidate occurred in "+hold+" of observations, respectively. Those observations are included in N and listed separately in the camera-level audit.",{rowHeight:35});
join(p,13,5,"The shared SEG checkpoint and scoring rules match E02. Fixed input bands were calibrated to the archived bed location, and the C replay used the operational physical layout and candidate-selection rules for each field cycle.",{rowHeight:35});
join(p,14,5,"Leaf area anomalies use a separate denominator from the CAM0 archive. A pair is flagged when the ratio of consecutive calendar-day median areas (cm²) is ≥1.5 or ≤2/3.",{rowHeight:34});
join(p,16,5,"읽는 법",{fill:blue,rowHeight:25,font:{...font,color:"#FFFFFF",bold:true}});
join(p,17,5,"정배정·오배정·미할당은 한 장의 상추 관측 단위입니다. 예를 들어 원본의 b3을 C가 b3으로 저장할 수 있도록 배정하면 정배정입니다. 기간 연결 성능은 기존 E03 포기쌍 표에서 확인할 수 있습니다.",{rowHeight:38});
const cam2field = data.cameras.find(r=>r.cycle===3 && r.camera==="CAM2");
const heldBed65 = data.frames.filter(r=>r.cycle===3 && r.camera==="CAM2" && r.bed==="Bed65" && r.native_qc==="HOLD").length;
join(p,18,5,"실제 4작기 CAM2에서 정배정은 "+value(cam2field.correct,cam2field.N)+", 미할당은 "+
  value(cam2field.unassigned,cam2field.N)+", SEG 대조 보류는 "+value(cam2field.match_hold,cam2field.N)+
  "입니다. Bed65 CAM2에서는 "+heldBed65+"장의 저장 자리배치 상태가 HOLD였습니다.",{rowHeight:42});
join(p,19,5,"표본의 촬영 시기와 카메라 구성이 다릅니다. 외부 검수는 작기마다 원본 45장에 한정되며, 원본 판독에서 슬롯을 확정할 수 없는 관측은 분모에서 제외했습니다.",{rowHeight:32});

const c = sheet("2 카메라별",[99,98,86,86,94,151,151,151,151,121,107,123],19);
heading(c,12,"카메라별 물리 슬롯 검수","미할당을 공통 SEG 미검출과 일대일 SEG 후보 배정 실패로 나눴습니다.");
const cameraHeaders = ["논문 작기","실제 작기","카메라","프레임","분모 N","정배정","오배정","미할당","SEG 대조 보류","원본 판정불가","SEG 미검출","후보 미배정"];
const cameraRows = data.cameras.map(r=>["Cycle "+r.cycle,r.actual_cycle+"작기",r.camera,r.frames,r.N,
  value(r.correct,r.N),value(r.wrong,r.N),value(r.unassigned,r.N),value(r.match_hold,r.N),
  r.raw_unknown,r.seg_miss,r.assignment_miss]);
table(c,cameraHeaders,4,cameraRows,28);
join(c,15,12,"정배정 + 오배정 + 미할당 + SEG 대조 보류 = N. 원본 판정불가는 물리 슬롯을 확정할 수 없었으므로 N에서 제외했습니다.",
  {fill:pale, rowHeight:31});
join(c,16,12,"대조 보류는 원본의 식재구를 판정할 수 있지만 SEG 윤곽 안에 서로 다른 포기가 들어가거나 후보 윤곽이 불명확해 일대일로 대응하기 어려운 경우입니다.",{rowHeight:31});
join(c,17,12,"본작기의 원본 판정불가에는 기존 E02 원장의 uncertain만 포함했습니다. 빈 홀, 시야 밖 및 완전 가림은 여기 표시하지 않습니다.",{rowHeight:31});

const f = sheet("3 외부 프레임",[189,110,81,75,80,150,100,95,95,95,110,104,108,114,115,112,149,185,190,86,86,101],data.frames.length+7);
heading(f,22,"외부 두 작기 프레임과 GT 오버레이","프레임 ID 순서로 원본, BED, 오버레이를 열 수 있습니다. A·B·C는 방문 시점입니다.");
const frameHead = ["프레임 ID","BED","논문 작기","실제 작기","카메라","촬영 일시","GT N","정배정","오배정","미할당","대조 보류","원본 판정불가",
  "공통 후보 수","C 배정 수","C 자리배치 QC","C 제외 슬롯","원본 WxH","BED 위치 xyxy","SEG 입력 xyxy","원본 대조","BED 대조","GT·C 그림"];
const frameList = data.frames.map(r=>[r.frame,r.bed,r.cycle,r.actual_cycle??r.cycle+1,r.camera,r.datetime,r.N,r.correct,
  r.wrong,r.unassigned,r.match_hold,r.raw_unknown,r.shared_seg_count,r.c_assigned_count,r.native_qc,r.native_excluded_slots,
  r.width+" × "+r.height,r.bed_box.join(", "),r.seg_box.join(", "),"","",""]);
table(f,frameHead,4,frameList,25);
const flinks = data.frames.map(r=>[url(r.raw_copy,"원본 열기"),url(r.bed_copy,"BED 열기"),url(r.overlay,"그림 열기")]);
f.getRangeByIndexes(4,19,flinks.length,3).formulas = flinks;
f.getRangeByIndexes(4,19,flinks.length,3).format.font = {...font,color:"#075E91",underline:"single"};

const d = sheet("4 외부 포기별",[189,85,83,87,92,155,80,89,89,100,110,102,92,171,158,165,219,137,415],data.detail.length+7);
heading(d,19,"외부 두 작기 포기별 판독 및 채점","P 번호는 프레임 안의 검수 순서입니다. X, Y는 원본 이미지 픽셀 좌표입니다.");
const detailHead = ["프레임 ID","논문 작기","실제 작기","카메라","BED","촬영 일시","포기 ID","원본 X","원본 Y","GT 슬롯",
  "GT 상태","시야 경계","SEG ID","SEG 대조","근접/겹친 후보","C 배정 슬롯","C 배정 판정","SEG 신뢰도","정답 판독 근거"];
const detailRows = data.detail.map(r=>[r.frame,r.cycle,r.actual_cycle,r.camera,r.bed,r.date_time,r.id,r.x,r.y,r.slot,
  r.state==="visible"?"확정":"판정불가",r.boundary?"경계":"",r.seg,r.match,r.candidates,r.assigned,r.outcome,r.confidence,r.basis]);
table(d,detailHead,4,detailRows,24);
d.getRangeByIndexes(4,18,detailRows.length,1).format.horizontalAlignment="left";

const g = sheet("5 기준과 출처",[200,230,233,270,250],42);
heading(g,5,"계산 기준과 기록","재현에 필요한 표본, 모델, 물리 슬롯, 판정 규칙입니다.");
const reviewed = data.paper.filter(r=>r.cycle!==1).reduce((s,r)=>s+r.N,0);
const unclear = data.paper.filter(r=>r.cycle!==1).reduce((s,r)=>s+r.raw_unknown,0);
const records = [
  ["표본","Cycle 1은 E02의 A/B/C 비교가 가능한 26장입니다. 두 실증 작기는 E03 원본·BED 목록의 각 45장을 사용했습니다. 동일 포기가 같은 날 서로 다른 카메라에 찍혔을 때 각 프레임에서 별도 관측입니다."],
  ["정답","원본의 식재구, 베드 끝, 레일을 기준으로 physical t/b 슬롯을 표시한 뒤 SEG와 대조했습니다. 확정 포기 "+reviewed+"건을 집계하고 원본 판정불가 "+unclear+"건을 남겼습니다. 외부 GT 위치는 육안 예비 검수입니다."],
  ["SEG","E02 체크포인트와 설정을 그대로 사용했습니다. imgsz 1280, confidence 0.20, IoU 0.70, retina_masks True, 최소 폴리곤 면적 80px²."],
  ["입력 영역","카메라마다 원본 가로 전체의 고정 띠를 사용했습니다. E02 띠가 실증 BED 위치를 덮지 못하면 작기·카메라 단위로 재보정했습니다. 실제 4작기 CAM2는 3840 × 2160 원본입니다."],
  ["C 재현","실증에서 보관한 C의 물리 자리배치와 작기별 선택 규칙에 공통 SEG 후보를 넣었습니다. 로컬 추가 검출은 사용하지 않았습니다. 본작기와 실증의 자리배치 캘리브레이션 및 C 구현은 작기별 운영본입니다."],
  ["매칭","GT 중심점이 SEG 마스크 하나에만 들어가고 해당 SEG에 다른 GT가 없으면 일대일입니다. 겹치거나 가까운 후보만 있으면 대조 보류입니다. 근접 반경은 E02 62px(CAM0/1), 51px(CAM2)이며 4K 판정 좌표는 E02 원본 해상도로 환산했습니다."],
  ["판정","일대일 SEG가 실제 t/b와 같으면 정배정, 다른 이름이면 오배정입니다. 근접 후보도 없는 미검출과 일대일 SEG는 있지만 C 배정 없는 경우를 미할당으로 셉니다. 원본 판정불가만 N에서 제외합니다."],
  ["면적","CAM0 전수 보관본의 같은 베드·슬롯 유효 cm² 행을 날짜별 중앙값으로 묶었습니다. 달력상 전일 대비 ≥1.5 또는 ≤2/3에 해당하는 일수를 셌습니다. 면적은 추정 스케일을 적용한 값입니다."],
];
for (const [i,[label,body]] of records.entries()) {
  const r = 4+2*i;
  join(g,r,5,label,{fill:blue,rowHeight:23,font:{...font,color:"#FFFFFF",bold:true}});
  join(g,r+1,5,body,{fill:pale,rowHeight:37});
}
const references = [
  ["Cycle 1 판정 원장",data.sources.main,data.sources.main_sha256],
  ["면적 급변 결과",data.sources.area,data.sources.area_sha256],
  ["실증 GT 좌표",data.sources.gt,data.sources.gt_sha256],
  ["공통 SEG 모델",data.sources.seg.model,data.sources.seg.model_sha256],
  ["실제 3작기 자리배치 DB",data.sources.assignment.archived_geometry[0],""],
  ["실제 4작기 자리배치 DB",data.sources.assignment.archived_geometry[1],""],
  ["검수 근거 JSON",evidence+"/E03_단일프레임_채점_근거.json",""],
];
let idx = 21;
for (const [name,s,hash] of references) {
  join(g,idx,5,name,{fill:blue,rowHeight:23,font:{...font,color:"#FFFFFF",bold:true}});
  const rr=g.getRange("A"+(idx+1)+":E"+(idx+1)); rr.merge();
  g.getRange("A"+(idx+1)).formulas = [[url(s,s)]];
  rr.format = {font:{...font,color:"#075E91",underline:"single"},verticalAlignment:"center",wrapText:true,rowHeight:33};
  if(hash) join(g,idx+2,5,"SHA-256 "+hash,{rowHeight:25});
  idx += hash ? 3 : 2;
}
await fs.copyFile(path.join(work,"e03_scored.json"),path.join(work,evidence,"E03_단일프레임_채점_근거.json"));
for (const [s,r,name] of [[p,"A1:E19","paper"],[c,"A1:L17","camera"]]) {
  const preview = await wb.render({sheetName:s.name,range:r,scale:1,format:"png"});
  await fs.writeFile(path.join(work,name+".png"),new Uint8Array(await preview.arrayBuffer()));
}
const product = await SpreadsheetFile.exportXlsx(wb);
await product.save(path.join(work,filename));
console.log(filename, JSON.stringify(paperRows));
