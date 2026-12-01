(function(root){
  'use strict';
  const VERSION='course-pl-tetra-v1';
  const origins={provided:'supplied',participant:'generated',refined:'refined',unknown:'not recorded',not_completed:'not completed'};
  const metrics={
    mean_alignment_error_deg:{label:'Mean stress alignment error',unit:'°',stage:'field',description:'Principal stress direction versus the exported layer plane. Lower is better for this objective; this is not a mechanical strength test.'},
    p95_alignment_error_deg:{label:'95th percentile alignment error',unit:'°',stage:'field',description:'The upper tail of stress-to-layer-plane error on the same valid tensile source cells.'},
    support_violating_area_fraction:{label:'Support-angle violating area',unit:'%',scale:100,stage:'field',description:'Surface-area fraction exceeding the 132° outward-normal convention, excluding the 2 mm base band.'},
    arm_plane_mismatch_deg:{label:'T arm-plane mismatch',unit:'°',stage:'field',description:'Sign-invariant regional layer-plane mismatch across the two arms. This describes orientation, not feasibility.'},
    layer_count:{label:'Number of layer patches',unit:'',stage:'layers',description:'Saved layer patches. A split layer can contain several patches; this is a geometry count.'},
    toolpath_points:{label:'Toolpath waypoints',unit:'',stage:'toolpaths',description:'Recomputed from the saved toolpath arrays. Fewer points can reduce data size; geometry and normal tolerances still matter.'},
    extrusion_length_mm:{label:'Extrusion path length',unit:' mm',stage:'toolpaths',description:'Sum of saved extrusion edges. Explicit travel breaks are excluded.'},
    normal_height_p95_mm:{label:'95th percentile normal height',unit:' mm',stage:'toolpaths',description:'Positive stored normal-ray heights. Inspect unresolved and zero-height points separately.'},
    linked_run_waypoint_reduction_fraction:{label:'Linked run waypoint reduction',unit:'%',scale:100,stage:'toolpaths',description:'Before/after waypoint counts recorded by the linked planning run. These are run diagnostics, separate from the recomputed saved-geometry counts.'},
    recorded_support_normal_over_limit_points:{label:'Over-limit support-normal height points',unit:'',stage:'toolpaths',description:'Recorded job-level height failures. Repeated patch counters are counted once. Missing checks are not zero.'},
    recorded_unbacked_support_runs:{label:'Unbacked support runs',unit:'',stage:'toolpaths',description:'Recorded support backing failures after seam repairs. A floating run needs a supported start or physical reinforcement.'},
    recorded_unresolved_height_points:{label:'Unresolved height points',unit:'',stage:'toolpaths',description:'Recorded unresolved height findings. Export warns and uses nominal fallback where needed.'},
    recorded_unverified_support_points:{label:'Unverified support points',unit:'',stage:'toolpaths',description:'Recorded support points without verified thickness. Export warns and continues.'},
    recorded_invalid_height_points:{label:'Invalid height points',unit:'',stage:'toolpaths',description:'Recorded invalid height findings. Unusable numeric heights use nominal fallback with warnings.'}
  };
  function validateResult(r){
    if(!r||r.format!=='siggraph-course-result'||r.version!==1||r.evaluation_version!==VERSION)throw Error('Unsupported report or evaluation version. Export a current course result.');
    for(const k of ['submission_id','case_id','model','created_utc'])if(typeof r[k]!=='string'||!r[k]||r[k].length>200)throw Error('Invalid report identity.');
    for(const k of ['participant_id','result_label'])if(r[k]!==undefined&&(typeof r[k]!=='string'||!r[k]||r[k].length>200))throw Error('Invalid report label.');
    if(!r.metrics||typeof r.metrics!=='object'||!r.stages||typeof r.stages!=='object')throw Error('Report metrics or stage origins are missing.');
    for(const v of Object.values(r.metrics))if(typeof v==='number'&&!Number.isFinite(v))throw Error('Report contains a nonfinite metric.');
    for(const k of ['field','layers','toolpaths'])if(!r.stages[k]||!Object.hasOwn(origins,r.stages[k].origin))throw Error('Report has an invalid stage origin.');
    for(const k of Object.keys(metrics))if(r.metrics[k]!==undefined&&(typeof r.metrics[k]!=='number'||!Number.isFinite(r.metrics[k])||r.metrics[k]<0))throw Error('Invalid numerical metric: '+k);
    if(r.collision?.colliding_roots!==undefined&&(!Number.isInteger(r.collision.colliding_roots)||r.collision.colliding_roots<0||!Number.isInteger(r.collision.roots_checked)||r.collision.roots_checked<r.collision.colliding_roots))throw Error('Invalid sampled collision counts.');
    return r;
  }
  function unpack(data){
    if(data?.format==='siggraph-course-collection'){
      if(data.version!==1||data.evaluation_version!==VERSION||!Array.isArray(data.results)||data.results.length>500)throw Error('Unsupported or oversized comparison collection.');
      return data.results.map(validateResult);
    }
    return [validateResult(data)];
  }
  function latestResults(items){
    const latest=new Map();
    for(const r of [...items].sort((a,b)=>a.created_utc.localeCompare(b.created_utc)))latest.set(r.participant_id?'legacy\0'+r.participant_id+'\0'+r.case_id:'local\0'+r.submission_id,r);
    return [...latest.values()];
  }
  function summary(items){return {submissions:items.length,participants:new Set(items.map(r=>r.participant_id).filter(Boolean)).size,
    participant_field_cases:items.filter(r=>['participant','refined'].includes(r.stages.field.origin)).length,
    supplied_field_cases:items.filter(r=>r.stages.field.origin==='provided').length};}
  const resultLabel=r=>r.result_label||r.participant_id||r.case_id+' · run '+r.submission_id.slice(0,8);
  root.CourseLab={validateResult,unpack,latestResults,summary,resultLabel};
  if(typeof document==='undefined'){if(typeof module!=='undefined')module.exports=root.CourseLab;return;}
  const data=root.COURSE_DATA||{references:{cases:{},baselines:{}},examples:[],initial_results:[]};
  const refs=data.references.cases||{};let results=latestResults((data.initial_results||[]).map(validateResult));
  let model=results[0]?.model||'T';let metric='mean_alignment_error_deg';
  const $=id=>document.getElementById(id);
  const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;};
  const modelName=m=>({T:'T-bracket',A:'A-bracket',Fertility:'Fertility',emnbossed_Shape:'Embossed shape','Interpolation demo':'Interpolation demo'})[m]||m;
  function caseLabel(id){
    if(id==='Interpolation_demo')return 'Synthetic two-guide workflow';
    if(id==='emnbossed_Shape_interpolation')return 'Own-surface interpolation';
    if(id.startsWith('Fertility'))return id.includes('without')?'Collision off':'Collision on';
    const bits=[id.includes('5axis')?'5-axis':'3-axis'];
    if(id.includes('4p5'))bits.push('4.5 mm');else if(id.includes('8mm'))bits.push('8 mm');
    if(id.startsWith('T_'))bits.push(id.includes('Z_init')?'+Z start':'Stress start');
    return bits.join(' · ');
  }
  function download(value,name){const blob=new Blob([JSON.stringify(value,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=el('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  function setModel(m){model=m;metric=(m==='Fertility'?'support_violating_area_fraction':m==='emnbossed_Shape'||m==='Interpolation demo'?'toolpath_points':'mean_alignment_error_deg');render();}
  root.CourseLab.selectModel=setModel;
  function error(message){$('error').hidden=!message;$('error').textContent=message||'';}
  function render(){
    const stats=summary(results);$('stat-results').textContent=stats.submissions;$('stat-trained').textContent=stats.participant_field_cases;$('stat-supplied').textContent=stats.supplied_field_cases;
    const models=['emnbossed_Shape','Fertility','A','T'];if(results.some(r=>r.model==='Interpolation demo'))models.push('Interpolation demo');
    const tabs=$('model-tabs');tabs.replaceChildren();for(const m of models){const b=el('button','model-tab',m==='Interpolation demo'?'Demo':modelName(m));b.type='button';b.setAttribute('aria-pressed',String(model===m));b.onclick=()=>setModel(m);tabs.append(b);}
    const known=new Set();for(const r of Object.values(refs).filter(r=>r.model===model))for(const key of Object.keys(r.metrics))known.add(key);
    for(const r of results.filter(r=>r.model===model))for(const key of Object.keys(r.metrics))known.add(key);
    if(data.references.baselines?.[model])for(const key of Object.keys(data.references.baselines[model]))known.add(key);
    const choices=Object.keys(metrics).filter(k=>known.has(k));if(!choices.includes(metric))metric=choices[0]||(model==='emnbossed_Shape'?'toolpath_points':'mean_alignment_error_deg');
    $('metric').replaceChildren();for(const key of choices.length?choices:[metric]){const opt=el('option',null,metrics[key].label);opt.value=key;$('metric').append(opt);}$('metric').value=metric;
    drawChart();drawCards();drawCollisions();
  }
  function drawChart(){
    const spec=metrics[metric];$('chart-title').textContent=modelName(model)+' / '+spec.label;$('chart-description').textContent=spec.description;
    const rows=[];const highlighted=new Set();const selected=results.filter(r=>r.model===model);
    for(const r of selected)if(r.stages[spec.stage]?.origin==='provided')for(const id of r.stages[spec.stage].reference_ids||[])highlighted.add(id);
    const baseline=data.references.baselines?.[model];if(baseline&&Number.isFinite(baseline[metric]))rows.push({label:'Planar',value:baseline[metric],detail:'Supplied planar reference',reference:true});
    for(const [id,r] of Object.entries(refs))if(r.model===model&&Number.isFinite(r.metrics[metric]))rows.push({label:caseLabel(id),value:r.metrics[metric],detail:'Supplied reference',reference:true,highlight:highlighted.has(id)});
    for(const r of selected){const origin=r.stages[spec.stage]?.origin;
      if(spec.stage==='field'&&r.reference_comparison_available===false&&Object.values(refs).some(x=>x.model===model))continue;
      if(origin==='provided'&&(r.stages[spec.stage].reference_ids||[]).some(id=>refs[id]&&Number.isFinite(refs[id].metrics[metric])))continue;
      if(Number.isFinite(r.metrics[metric]))rows.push({label:resultLabel(r),value:r.metrics[metric],detail:caseLabel(r.case_id)+' · '+(origins[origin]||'not recorded'),reference:origin==='provided',unknown:origin==='unknown'});
    }
    const chart=$('chart');chart.replaceChildren();
    if(!rows.length)chart.append(el('div','empty-chart','No evaluated '+spec.label.toLowerCase()+' for this model yet. Load a result to begin.'));
    const maximum=Math.max(1e-9,...rows.map(r=>r.value*(spec.scale||1)));
    for(const row of rows){const value=row.value*(spec.scale||1);const line=el('div','bar-row'+(row.highlight?' highlight':''));const label=el('div','bar-label',row.label);label.append(el('small',null,row.detail));const track=el('div','bar-track');const fill=el('div','bar-fill'+(!row.reference?' participant':'')+(row.unknown?' unknown':''));fill.style.width=Math.max(value?0.3:0,100*value/maximum)+'%';track.append(fill);const text=Number.isInteger(value)&&!spec.unit?value.toLocaleString():value.toFixed(value>=100?1:2);const number=el('div','bar-value',text+spec.unit);line.append(label,track,number);line.setAttribute('aria-label',row.label+': '+text+spec.unit);chart.append(line);}
    $('chart-note').textContent='Supplied-field results highlight their matching reference instead of duplicating its field curve. Layer and toolpath contributions are compared using their own stage origins. Lower values are not an overall quality score.';
    $('case-notes').textContent=model==='T'?'The supplied 3-axis +Z case retains 14 sampled collision origins. The 5-axis T cases have no requested collision check. Similar alignment can still produce very different arm orientations.':model==='A'?'The 8 mm and 4.5 mm references use different head footprints as well as different underside clearances. This comparison changes two tool-profile properties.':model==='Fertility'?'Support-angle and collision objectives can trade off. A low support-angle violation does not establish collision clearance.':model==='Interpolation demo'?'This is a synthetic curved-guide workflow test. The course uses the supplied embossed-shape mesh. Mesh resolution, waypoint density and infill density are separate controls.':'Use the supplied embossed-shape mesh for own-surface interpolation. Compare curved and planar layers from the same model.';
  }
  function drawCards(){
    const container=$('result-cards');container.replaceChildren();const items=results.filter(r=>r.model===model);
    if(!items.length){container.append(el('div','empty-results','No local result loaded for '+modelName(model)+'. The comparison above contains supplied references only.'));return;}
    for(const r of items){const card=el('article','result-card');const top=el('div','result-card-top');top.append(el('h4',null,resultLabel(r)));const save=el('button','text-button','Save metrics ↓');save.onclick=()=>download(r,r.case_id+'__'+r.submission_id.slice(0,8)+'.course.json');top.append(save);card.append(top,el('p','case-id',caseLabel(r.case_id)+' · '+r.created_utc.slice(0,10)));
      const stages=el('div','stage-row');for(const stage of ['field','layers','toolpaths'])stages.append(el('span','stage-badge '+r.stages[stage].origin,stage+': '+origins[r.stages[stage].origin]));card.append(stages);
      for(const key of ['mean_alignment_error_deg','p95_alignment_error_deg','support_violating_area_fraction','arm_plane_mismatch_deg']){
        if(Number.isFinite(r.metrics[key])){const spec=metrics[key];card.append(el('p','micro',spec.label+': '+(r.metrics[key]*(spec.scale||1)).toFixed(2)+spec.unit));}
      }
      if(r.stages.toolpaths.origin!=='not_completed'){
        const status=r.metrics.toolpath_validation_status||'not_evaluated';
        const labels={recorded_checks_clear:'Recorded height/backing checks clear',recorded_checks_with_warnings:'Checks complete; support heights clamped with warnings',needs_review:'Height/backing checks need review',inspection_only:'Inspection-only snapshot',not_evaluated:'Height/backing checks not recorded'};
        card.append(el('p','micro',labels[status]||labels.not_evaluated));
        for(const key of ['recorded_support_normal_over_limit_points','recorded_unbacked_support_runs','recorded_unresolved_height_points','recorded_invalid_height_points','recorded_unverified_support_points']){
          const value=r.metrics[key];card.append(el('p','micro',metrics[key].label+': '+(Number.isFinite(value)?value.toLocaleString():'Not recorded')));
        }
      }
      if(r.notes)card.append(el('p','observation',r.notes));for(const warning of r.warnings||[])card.append(el('div','warning',warning));
      const zero=r.metrics.zero_height_points;if(zero>0)card.append(el('div','warning',zero+' saved toolpath points have zero height. Inspect the height diagnostics.'));
      if((r.stages.field.reference_ids||[]).length)card.append(el('p','micro','Field arrays match a supplied reference. This is numerical equivalence, not proof of who ran training.'));
      container.append(card);
    }
  }
  function drawCollisions(){
    const table=$('collision-table');table.replaceChildren();const rows=[];
    for(const [id,r] of Object.entries(refs))if(r.model===model){const n=r.metrics.nominal_collision_check;rows.push({label:caseLabel(id)+' · reference',check:n?{...n,basis:r.nominal_check_basis}:null});}
    for(const r of results.filter(r=>r.model===model)){
      if(r.stages.field.origin==='provided'&&(r.stages.field.reference_ids||[]).includes(r.case_id))continue;
      rows.push({label:resultLabel(r)+' · '+caseLabel(r.case_id),check:r.collision?.status!=='not_evaluated'?r.collision:null});
    }
    for(const row of rows){const tr=el('tr');const a=el('td',null,row.label);const b=el('td');const check=row.check;let text='Not evaluated',cls='unknown';
      if(check&&Number.isFinite(check.colliding_roots)){text=check.colliding_roots.toLocaleString()+' / '+check.roots_checked.toLocaleString();cls=check.colliding_roots?'bad':'good';}
      b.append(el('span','collision-badge '+cls,text));tr.append(a,b,el('td',null,check?.basis||'No check attached. Unchecked does not mean collision-free.'));table.append(tr);}
    if(!rows.length){const tr=el('tr');const td=el('td',null,'No collision evaluation attached for this model.');td.colSpan=3;tr.append(td);table.append(tr);}
  }
  async function loadFiles(files){
    error('');const incoming=[];const failures=[];
    for(const file of files){try{if(file.size>5_000_000)throw Error('Use the small report JSON, not a geometry archive.');incoming.push(...unpack(JSON.parse(await file.text())));}catch(e){failures.push(file.name+': '+e.message);}}
    if(incoming.length){results=latestResults([...results,...incoming]);if(results.length>500){error('Load at most 500 results at once.');results=results.slice(-500);}model=incoming[0].model;render();$('status').textContent='Loaded '+incoming.length+' result(s). Local attempts are kept separately for comparison.';}
    if(failures.length)error(failures.join(' '));
  }
  function sample(which){const example=(data.examples||[]).find(r=>which==='interpolation'?['Interpolation demo','emnbossed_Shape'].includes(r.model):r.model==='T');if(!example){error('No matching demonstration report is bundled. Load a result JSON to compare.');return;}results=latestResults([...results,validateResult(example)]);setModel(example.model);$('status').textContent='Loaded a supplied demonstration result. Compare it locally with your own results.';error('');$('compare').scrollIntoView({behavior:'smooth'});}
  $('result-files').addEventListener('change',e=>{loadFiles(e.target.files);e.target.value='';});
  const drop=$('drop-zone');drop.onclick=()=>$('result-files').click();drop.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('result-files').click();}};
  for(const event of ['dragenter','dragover'])drop.addEventListener(event,e=>{e.preventDefault();drop.classList.add('dragging');});
  drop.addEventListener('dragleave',()=>drop.classList.remove('dragging'));drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('dragging');loadFiles(e.dataTransfer.files);});
  $('metric').onchange=e=>{metric=e.target.value;drawChart();};
  $('try-example').onclick=()=>sample('T');$('load-interpolation').onclick=()=>sample('interpolation');
  $('try-example').hidden=!(data.examples||[]).some(r=>r.model==='T');
  $('load-interpolation').hidden=!(data.examples||[]).some(r=>['Interpolation demo','emnbossed_Shape'].includes(r.model));
  $('clear-results').onclick=()=>{results=[];error('');$('status').textContent='Loaded results cleared. Supplied references remain.';if(model==='Interpolation demo')model='T';render();};
  $('download-collection').onclick=()=>download({format:'siggraph-course-collection',version:1,evaluation_version:VERSION,results,summary:summary(results)},'comparison.course.json');
  for(const button of document.querySelectorAll('[data-model]'))button.onclick=()=>{setModel(button.dataset.model);$('compare').scrollIntoView({behavior:'smooth'});};
  if(data.initial_results?.length){$('toolkit-download').hidden=true;document.querySelector('.hero').hidden=true;$('exercises').hidden=true;$('submit').hidden=true;$('status').textContent='Local report loaded. Add more result JSON files to compare.';}
  render();
})(typeof window!=='undefined'?window:globalThis);
