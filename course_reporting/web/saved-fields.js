(function(){
'use strict';const target=document.getElementById('saved-field-downloads');if(!target)return;
const groups=window.COURSE_LESSONS?.saved_field_downloads||[];
const heading=document.createElement('h2');heading.textContent='Saved fields for comparison';target.append(heading);
for(const group of groups){const section=document.createElement('section'),title=document.createElement('h3'),note=document.createElement('p'),list=document.createElement('ul');title.textContent=group.title;note.textContent=group.note;section.append(title,note,list);for(const item of group.files){const li=document.createElement('li'),a=document.createElement('a');a.textContent=item.label;a.href=item.file;a.download=item.file.split('/').pop();li.append(a);list.append(li)}target.append(section)}
})();
