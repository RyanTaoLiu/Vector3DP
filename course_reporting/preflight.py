"""Check the offline course materials without Qt, training or a network."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile


def assignment(path, prefix):
    text=path.read_text(encoding='utf-8-sig')
    if not text.startswith(prefix):raise ValueError('Unexpected data assignment: '+path.name)
    return json.loads(text[len(prefix):].strip().rstrip(';'))


def check_package(root=None):
    root=Path(root or Path(__file__).resolve().parents[1]).resolve()
    course=root/'course_reporting';web=course/'web';checks=[];errors=[]
    def check(label, action):
        try:action();checks.append(label)
        except (OSError,ValueError,KeyError,AssertionError,zipfile.BadZipFile) as error:
            errors.append(dict(check=label,detail=str(error) or 'Expected course setting or asset is missing.'))
    def require(value, message):
        if not value:raise ValueError(message)
    lessons={}
    def lesson_checks():
        content=assignment(web/'lessons.js','window.COURSE_LESSONS=')
        lessons.update({x['id']:x for x in content['lessons']})
        a=lessons['a'];settings=a['steps'][8]['settings']
        require(settings.get('refine_support_heights') is False,'A-bracket automatic refinement must be off.')
        require(settings.get('regular_support_infill') is True,'A-bracket support infill must be enabled.')
        require(settings.get('regular_support_density')==.15,'Course support infill density must be 0.15.')
        require(settings.get('contact_density')==.35,'Half-A contact infill density must be 0.35.')
        require(settings.get('check_support_backing') is False,'Course support-start checking must be disabled.')
        require(settings.get('repair_support_backing') is False,'Course support-start repair must be disabled.')
        require(a['steps'][9]['settings'].get('check_support_backing') is False,'Course A1 support-start checking must be disabled.')
        require(a['steps'][7]['settings'].get('all_layers') is True,'Complete A-bracket stack required.')
        require(a['steps'][7]['settings'].get('skip_unrooted_contacts') is True,'Course previews must allow unrooted contacts to be skipped and reported.')
        require((root/'MultiAxisPrinting-dev/data/mesh/A_bracket_half_scale_model_only.vtu').is_file(),'Half-A FEA starter missing.')
        require('Half_FEA_0p5_model_only.vtu' not in json.dumps(content),'Obsolete half-A starter filename remains.')
        for lesson in lessons.values():
            for step in [*lesson['steps'],*lesson.get('provided',[]),*(s for steps in lesson.get('variant_steps',{}).values() for s in steps)]:
                if step.get('image'):require((web/'lesson-assets'/step['image']).is_file(),'Screenshot missing: '+step['image'])
                if step.get('download'):require((web/step['download']).is_file(),'Prepared preview missing: '+step['download'])
        for name in ('instructions.html','index.html','guide.js','app.js','style.css','guide.css'):
            require((web/name).is_file(),'Offline page dependency missing: '+name)
        require('\ufffd' not in json.dumps(content,ensure_ascii=False),'Replacement character in lesson text.')
    check('Offline lessons, controls, screenshots and starter',lesson_checks)

    def input_checks():
        content=assignment(web/'lessons.js','window.COURSE_LESSONS=')
        required=content.get('required_inputs',[])
        require({r['lesson'] for r in required}=={'planar','fertility','a','t','interpolation'},'Exercise input inventory is incomplete.')
        models=json.loads((root/'MODEL_MANIFEST.json').read_text(encoding='utf-8'))
        for row in models:
            path=root/'MultiAxisPrinting-dev/data/mesh'/row['file']
            require(path.is_file(),'Supplied model missing: '+row['file'])
            require(path.stat().st_size==row['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],'Supplied model differs from its manifest: '+row['file'])
        for row in required:
            source=root/row['source_file'];download=web/row['download']
            require(source.is_file() and download.is_file(),'Exercise input missing: '+row['lesson'])
            require(hashlib.sha256(source.read_bytes()).hexdigest()==row['sha256'],'Exercise input hash mismatch: '+row['lesson'])
            with zipfile.ZipFile(download) as archive:
                require(archive.namelist()==[source.name],'Unexpected mesh ZIP members: '+row['download'])
                require(archive.read(source.name)==source.read_bytes(),'Mesh ZIP differs from input: '+row['download'])
        record=json.loads((web/'supplied-files/manifest.json').read_text(encoding='utf-8'))
        included={r['file'] for r in record['items']}
        require(all(row['download'] in included for row in required),'An exercise input is absent from the classified downloads.')
    check('Every exercise input, model manifest and classified mesh download',input_checks)

    def reference_checks():
        catalog=json.loads((course/'references/catalog.json').read_text(encoding='utf-8'))
        require(assignment(web/'data.js','window.COURSE_DATA=')['references']==catalog,'Offline report references are stale or empty.')
        for model in catalog['models'].values():require((course/'references'/model['source']).is_file(),'Reference volume missing.')
        cases=catalog['cases']
        for key in ('A_3axis_8mm','A_3axis_4p5mm','A_5axis_collision','T_3axis_8mm_stress_init','Fertility_with_collision'):
            require(cases[key]['metrics']['nominal_collision_check']['colliding_roots']==0,'Unexpected reference collision result: '+key)
        require(cases['T_3axis_8mm_Z_init']['metrics']['nominal_collision_check']['colliding_roots']==14,'T residual-hit diagnostic was altered.')
        require(cases['Fertility_without_collision']['metrics']['nominal_collision_check']['colliding_roots']==5335,'Fertility negative example was altered.')
        for key in ('T_5axis_Z_init','T_5axis_stress_init'):
            require(cases[key]['metrics'].get('nominal_collision_check') is None,'Unchecked T case must remain not evaluated.')
    check('Report references and deliberately flagged examples',reference_checks)
    def starter_checks():
        record=json.loads((web/'lesson-assets/course_starters.json').read_text(encoding='utf-8'))
        rows={row['case']:row for row in record['projects']}
        catalog=json.loads((course/'references/catalog.json').read_text(encoding='utf-8'))
        require(set(catalog['cases']).issubset(rows),'Assigned portable field starters are missing.')
        require('A_half_8mm_complete_practical' in rows,'Complete-practical starter is missing.')
        with zipfile.ZipFile(web/'lesson-assets'/rows['A_half_8mm_complete_practical']['file']) as archive:
            project=json.loads(archive.read('project.mapproject'))
        settings=project['algorithm_settings']['Projected Model + Support Toolpaths']['parameters']
        require(settings.get('regular_support_infill') is True and settings.get('regular_support_density')==.15,
                'Portable starter must use 15% regular support infill.')
        for row in rows.values():
            path=web/'lesson-assets'/row['file']
            require(path.stat().st_size==row['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],'Starter checksum mismatch: '+row['file'])
            require(row.get('missing_links')==0,'Starter import was not verified: '+row['file'])
        content=assignment(web/'lessons.js','window.COURSE_LESSONS=')
        for case,relative in content['provided_projects'].items():require((web/relative).is_file(),'Assigned starter link is broken: '+case)
    check('Portable starter files and verified imports',starter_checks)
    def preview_checks():
        path=web/'lesson-assets/A_HALF_COURSE_VERIFIED.gcode.3mf'
        record=json.loads(path.with_suffix(path.suffix+'.json').read_text(encoding='utf-8'))
        require(record.get('regular_support_density')==.15,'Prepared program must match the 15% course recipe.')
        require(path.stat().st_size==record['bytes'],'Preview size mismatch.')
        require(hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'],'Preview SHA-256 mismatch.')
        with zipfile.ZipFile(path) as archive:
            require(archive.testzip() is None,'Preview ZIP CRC failed.')
            gcode=archive.read('Metadata/plate_1.gcode')
            require(hashlib.md5(gcode).hexdigest().upper()==archive.read('Metadata/plate_1.gcode.md5').decode().strip().upper(),'Plate G-code MD5 failed.')
        require(record.get('generated_from_fresh_FEA_and_training') is True,'The course program needs complete-run evidence.')
        require(record.get('automatic_refinement') is False,'The demonstrated run must keep automatic refinement off.')
        require(record.get('height_backing_status')=='recorded_checks_clear','Course height/backing checks did not pass.')
        require(record.get('A1_export_verification')=='passed','A1 program verification did not pass.')
    check('Regenerated complete-course A1 program integrity and checks',preview_checks)
    return dict(format='course-material-preflight',version=1,status='passed' if not errors else 'failed',
        checks=checks,errors=errors,scope='Offline materials and reference integrity only. Fresh training/support/path jobs require their own diagnostics; this does not certify physical printing.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=check_package();text=json.dumps(result,indent=2)
    if args.output:args.output.write_text(text+'\n',encoding='utf-8')
    print(text);return 0 if result['status']=='passed' else 1


if __name__=='__main__':raise SystemExit(main())
