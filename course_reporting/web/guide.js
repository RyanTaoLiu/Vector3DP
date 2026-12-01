(function(){
  'use strict';
  const content=window.COURSE_LESSONS;if(!content)return;
  const section=document.getElementById('guide');if(!section)return;
  const revision=document.getElementById('course-revision');if(revision)revision.textContent=content.package_label;
  if(window.COURSE_DATA?.initial_results?.length){section.hidden=true;return;}
  const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;};
  let lesson=content.lessons[0];
  const progressKey='curved-slicing-course-progress-single-20261127';
  let progress={};try{progress=JSON.parse(localStorage.getItem(progressKey)||'{}');}catch{}
  const tabs=document.getElementById('guide-tabs'),body=document.getElementById('guide-body');
  function key(i){return lesson.id+'|'+document.getElementById('guide-variant').value+'|'+i;}
  function save(){try{localStorage.setItem(progressKey,JSON.stringify(progress));}catch{}}
  function updateProgress(){const boxes=[...body.querySelectorAll('.step-check')];document.getElementById('guide-progress').textContent=boxes.filter(b=>b.checked).length+' / '+boxes.length+' steps checked';}
  function render(){
    tabs.replaceChildren();for(const item of content.lessons){const button=el('button','model-tab',item.id==='start'?'Interface':item.title);button.type='button';button.setAttribute('aria-pressed',String(item.id===lesson.id));button.onclick=()=>{lesson=item;render();};tabs.append(button);}
    document.getElementById('guide-title').textContent=lesson.title;document.getElementById('guide-question').textContent=lesson.question;
    const variant=document.getElementById('guide-variant');const previous=variant.value;variant.replaceChildren();
    for(const [value,label] of lesson.variants){const option=el('option',null,label);option.value=value;variant.append(option);}variant.parentElement.hidden=!lesson.variants.length;
    if([...variant.options].some(o=>o.value===previous))variant.value=previous;
    drawSteps();
  }
  function drawSettings(parent,settings){if(!settings||!Object.keys(settings).length)return;const table=el('table','guide-settings');for(const [name,value] of Object.entries(settings)){const row=el('tr');row.append(el('th',null,name),el('td',null,typeof value==='object'?JSON.stringify(value):String(value)));table.append(row);}parent.append(table);}
  function drawSteps(){
    body.replaceChildren();const notes=el('aside','guide-notes');for(const note of lesson.notes||[])notes.append(el('p',null,note));body.append(notes);drawSettings(body,lesson.settings);for(const item of lesson.downloads||[]){const link=el('a','button secondary',item.label);link.href=item.file;link.download=item.file.split('/').pop();body.append(link);}
    if(lesson.id!=='start'&&content.tool_note)body.append(el('div','tool-placeholder',content.tool_note));
    const variant=document.getElementById('guide-variant').value;
    const steps=lesson.variant_steps?.[variant]||lesson.steps;
    steps.forEach((step,index)=>{const detail=el('details','guide-step');if(index===0)detail.open=true;const summary=el('summary');summary.append(el('span','step-number',String(index+1).padStart(2,'0')),el('span',null,step.title));detail.append(summary);const inner=el('div','guide-step-body');if(step.menu)inner.append(el('p','menu-path',step.menu));inner.append(el('p',null,step.body));drawSettings(inner,step.settings);if(step.check)inner.append(el('p','guide-check',step.check));
      if(step.compare_fields){const link=el('a','button secondary','Compare saved fields');link.href='field-comparison.html';inner.append(link);}
      if(step.folder_link){const link=el('a','button secondary','Open supplied course files');link.href=step.folder_link;inner.append(link);}
      if(step.download){const link=el('a','button secondary',step.download_label||'Open prepared preview');link.href=step.download;link.download=step.download.split('/').pop();inner.append(link);}
      if(step.image){const figure=el('figure');const link=el('a');link.href='lesson-assets/'+step.image;link.target='_blank';link.rel='noopener';const img=el('img');img.src=link.href;img.alt=step.caption||step.title;img.loading='lazy';link.append(img);figure.append(link,el('figcaption',null,step.caption||'Actual interface controls. Click to enlarge.'));inner.append(figure);}
      const label=el('label','completion-check');const checkbox=el('input','step-check');checkbox.type='checkbox';checkbox.checked=!!progress[key(index)];checkbox.onchange=()=>{progress[key(index)]=checkbox.checked;save();updateProgress();};label.append(checkbox,document.createTextNode(' I checked this stage in the interface'));inner.append(label);detail.append(inner);body.append(detail);});
    const finish=el('div','guide-finish');finish.append(el('h3',null,'Save the result and one observation'));
    if(document.body.dataset.mode==='instructions'||lesson.id==='planar'){finish.append(el('p',null,'Save your project and its assets together. Note what changed and bring one observation to the discussion. No submission is required.'));body.append(finish);updateProgress();return;}
    for(const instruction of content.reporting)finish.append(el('p',null,instruction));
    const cli=el('details');cli.append(el('summary',null,'Command-line reporting from this application folder'));
    cli.append(el('p',null,'Run course_report.py from this same application folder with the interface’s configured Python environment. The normal .mapproject must stay beside its _files folder.'));
    cli.append(el('pre',null,'python course_report.py export "my_project.mapproject" --case '+(document.getElementById('guide-variant').value||'T_3axis_8mm_stress_init')+' --output course_results'));
    finish.append(cli);const comparison=el('button','button secondary','Open the comparison bench ↗');comparison.onclick=()=>{if(lesson.model)window.CourseLab.selectModel(lesson.model);document.getElementById('compare').scrollIntoView({behavior:'smooth'});};finish.append(comparison);body.append(finish);updateProgress();
  }
  document.getElementById('guide-variant').onchange=drawSteps;
  document.getElementById('guide-reset').onclick=()=>{for(const name of Object.keys(progress))if(name.startsWith(lesson.id+'|'))delete progress[name];save();drawSteps();};
  for(const button of document.querySelectorAll('.exercise[data-model]'))button.onclick=()=>{lesson=content.lessons.find(x=>x.id===button.dataset.lesson)||content.lessons.find(x=>x.model===button.dataset.model)||content.lessons[0];render();section.scrollIntoView({behavior:'smooth'});};
  render();
})();
