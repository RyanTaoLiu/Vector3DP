"""Build a classified offline course-file index and one portable data archive."""
import base64
import hashlib
import html
import json
from pathlib import Path
import zipfile

README='''SUPPLIED COURSE FILES

01 Planar introduction: start with the half A model geometry; the planar field is optional.
02 Fertility: compare planar and collision-loss-enabled/disabled mesh fields in one workspace.
   Supplied saved workspaces are optional. Keep the recorded pose.
03 Half A: use the current comparison ZIP for its matching FEA and three fields.
   Earlier half-trained references are retained separately.
   The saved 8 mm field starter contains no generated supports, layers or toolpaths.
04 Optional T: extra field comparisons for later.
05 Reference previews: earlier checked software outputs, not a new 0.6 mm print qualification.
06 Supplement: embossed-shape source mesh and own-surface interpolation preview.

VTU: File > Import Mesh; compare original field volumes using Compare saved fields.
MAPPROJECT.ZIP: File > Import Portable Project into a new folder. Keep dependencies together.
GCODE.3MF: inspect the program in Bambu Studio Preview; do not re-slice as an ordinary mesh.
Individual VTU/VTP downloads on the course page use ZIP wrappers. In this all-files archive,
VTU/VTP/OBJ meshes are already unpacked into their exercise folders. Portable projects and comparison packs remain ZIPs.

These are supplied results. A field comparison is not measured mechanical strength.
Collision findings/not-checked states and physical-print limitations remain in each job report.
Field VTUs do not contain the neural checkpoint; use portable projects where linked jobs are needed.
No account, participant ID or submission is required.
'''


def group_for_file(groups, filename):
    matches=[group for group in groups if any(Path(item['file']).name==filename for item in group['files'])]
    if len(matches)!=1:raise ValueError('Expected one download group containing '+filename)
    return matches[0]


def build(root=None, *, bundle_url=None):
    root=Path(root or Path(__file__).resolve().parents[1]);web=root/'course_reporting/web'
    data=json.loads((web/'lessons.js').read_text(encoding='utf8').split('=',1)[1].strip().rstrip(';'))
    groups=data['saved_field_downloads'];items=[]
    external_projects=[]
    for group in groups:
        for item in group['files']:
            if item['file'].startswith('https://github.com/') and item['file'].endswith('.mapproject.zip'):
                external_projects.append(dict(file=item['file'],label=item['label'],role=group['note'],bytes=item['bytes'],sha256=item['sha256'],included_in_bundle=False))
    fertility=group_for_file(groups,'Fertility_planar_Z_up.vtu.zip')
    half_a=group_for_file(groups,'A_half_FEA.vtu.zip')
    optional_t=group_for_file(groups,'T_bracket_z_up_stress.vtu.zip')
    def add(relative,folder,label,role):
        source=web/relative
        if not source.is_file():raise ValueError('Missing supplied file: '+relative)
        member=folder+'/'+source.name
        if source.name.endswith(('.vtu.zip', '.vtp.zip', '.obj.zip')):
            with zipfile.ZipFile(source) as z:
                names=z.namelist()
                if names!=[source.name[:-4]]:raise ValueError('Unexpected mesh wrapper: '+relative)
            member=folder+'/'+source.name[:-4]
        items.append(dict(file=relative,folder=folder,label=label,role=role,archive_member=member,
            bytes=source.stat().st_size,sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    add('lesson-assets/A_half_model.vtu.zip','01_Planar_introduction','Half A model only','Start here: geometry, without a completed optimization.')
    add('lesson-assets/A_half_planar.vtu.zip','01_Planar_introduction','Half A planar field','Optional saved coordinate field for the introductory pipeline.')
    for item in fertility['files']:
        role=('Optional saved workspace; save your own project first and import this separately.' if item['file'].endswith('.mapproject.zip') else 'Mesh for the one-workspace exercise; extract and import with File > Import Mesh. Enabled/disabled describes collision loss during training.')
        add(item['file'],'02_Fertility',item['label'],role)
    for group in groups:
        for item in group['files']:
            if Path(item['file']).name.startswith('A_HALF_COLLISION_CHECKED_COMPARISON_'):
                add(item['file'],'03_Half_A/00_Current_comparison',item['label'],'Current ordered comparison: matching FEA and three fields together. Read its README and recorded collision counts.')
    for item in half_a['files']:
        if 'planar' in item['file']:continue
        folder='03_Half_A/01_Common_FEA' if '_FEA.vtu' in item['file'] else '03_Half_A/03_Continuation_project' if '.mapproject.zip' in item['file'] else '03_Half_A/02_Optimized_fields'
        add(item['file'],folder,item['label'],'Existing supplied study loading; use the matching common FEA source.' if '.vtu.zip' in item['file'] else 'Field starter: model, trained field and settings only; generate layers, supports and toolpaths next.')
    for item in optional_t['files']:add(item['file'],'04_Optional_T',item['label'],optional_t['note'])
    add('lesson-assets/A_HALF_COURSE_VERIFIED.gcode.3mf','05_Reference_previews','Earlier fine-spacing half A 3MF','Earlier saved program; not the optional new 0.6 mm preview.')
    add('lesson-assets/A_HALF_COURSE_VERIFIED.gcode.3mf.json','05_Reference_previews','Reference program checks','Read the recorded settings and limitations with the 3MF.')
    add('lesson-assets/emnbossed_Shape_z_up.vtp.zip','06_Supplement','Embossed-shape source mesh','Required input for own-surface interpolation; extract and import the VTP.')
    if (web/'lesson-assets/emnbossed_Shape_z_up.obj.zip').is_file():
        add('lesson-assets/emnbossed_Shape_z_up.obj.zip','06_Supplement','Embossed-shape source mesh (OBJ)','Optional OBJ format of the same source mesh.')
    add('lesson-assets/emnbossed_Shape_preview.gcode.3mf','06_Supplement','Surface interpolation preview','Optional supplementary exercise, outside the main sequence.')
    identity=hashlib.sha256(json.dumps(dict(items=items,readme=README),sort_keys=True).encode()).hexdigest()[:12]
    out=web/'supplied-files';out.mkdir(exist_ok=True)
    bundle=out/('SUPPLIED_COURSE_FILES_'+identity+'.zip')
    if not bundle.exists():
        with zipfile.ZipFile(bundle,'x',zipfile.ZIP_STORED) as z:
            z.writestr('README.txt',README)
            z.writestr('MANIFEST.json',json.dumps(items,indent=2))
            for row in items:
                source=web/row['file']
                if source.name.endswith(('.vtu.zip', '.vtp.zip', '.obj.zip')):
                    with zipfile.ZipFile(source) as raw:
                        z.writestr(row['archive_member'],raw.read(source.name[:-4]),compress_type=zipfile.ZIP_DEFLATED)
                else:z.write(source,row['archive_member'])
    with zipfile.ZipFile(bundle) as z:
        if z.testzip() is not None:raise ValueError('Supplied-file archive CRC check failed.')
        if z.read('README.txt').decode('utf8') != README:raise ValueError('Supplied-file archive README is stale.')
        if json.loads(z.read('MANIFEST.json')) != items:raise ValueError('Supplied-file archive inventory is stale.')
        for row in items:
            source=web/row['file'];actual=z.read(row['archive_member'])
            if source.name.endswith(('.vtu.zip', '.vtp.zip', '.obj.zip')):
                with zipfile.ZipFile(source) as raw:expected=raw.read(source.name[:-4])
            else:expected=source.read_bytes()
            if actual!=expected:raise ValueError('Archive differs from supplied source: '+source.name)
    if bundle_url:
        from urllib.parse import urlsplit
        parsed=urlsplit(bundle_url)
        if parsed.scheme!='https' or not parsed.netloc or not parsed.path.endswith('/'+bundle.name) or parsed.query or parsed.fragment:
            raise ValueError('Use the HTTPS release URL for this exact supplied-file archive.')
    download=bundle_url or bundle.name
    logo=base64.b64encode((web/'lesson-assets/dml-official-logo.png').read_bytes()).decode()
    body=[]
    for folder in dict.fromkeys(row['folder'].split('/')[0] for row in items):
        body.append('<h2>'+html.escape(folder.replace('_',' '))+'</h2><ul>')
        for row in items:
            if row['folder'].split('/')[0]!=folder:continue
            body.append('<li><a download="'+html.escape(Path(row['file']).name)+'" href="../'+html.escape(row['file'],quote=True)+'">'+html.escape(row['label'])+'</a><p>'+html.escape(row['role'])+'</p></li>')
        body.append('</ul>')
    if external_projects:
        body.append('<h2>Completed half A worked projects</h2><p>Separate downloads containing supports, model/support layers and toolpaths. Import each portable project into a new folder and keep its saved placement.</p><ul>')
        for row in external_projects:
            body.append('<li><a download href="'+html.escape(row['file'],quote=True)+'">'+html.escape(row['label'])+'</a><p>'+html.escape(row['role'])+'</p></li>')
        body.append('</ul>')
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Supplied course files</title><style>body{font:16px/1.5 system-ui;max-width:1000px;margin:32px auto;padding:0 20px;color:#17263a;background:#f5f7fa}header{display:flex;align-items:center;gap:16px}header img{width:100px;height:auto;background:white}a{color:#175b9c}li{margin:16px 0}li p{margin:4px 0;color:#52647a}.download{display:inline-block;background:#175b9c;color:white;padding:12px 18px;border-radius:5px}</style></head><body><header><img src="data:image/png;base64,'''+logo+'''" alt="Digital Manufacturing Lab logo"><h1>Supplied course files</h1></header><p><a href="../instructions.html">Back to course notes</a> · <a href="../index.html#compare">Comparison section</a></p><p>Start with the model-only input. Saved fields and completed projects are optional shortcuts and comparison references.</p><p><a class="download" download href="'''+html.escape(download,quote=True)+'''">Download core supplied files — classified folders ('''+str(round(bundle.stat().st_size/1024**2))+''' MiB ZIP)</a></p><p>Extract the all-files ZIP once. For individual mesh ZIP downloads, extract the VTU/VTP before importing it. Import portable project ZIPs using <strong>File → Import Portable Project</strong>.</p>'''+''.join(body)+'''<p>Keep the supplied pose. Changing pose, tool or loading creates a different study; inspect the linked diagnostics. Preview programs are not physical-print approval.</p></body></html>'''
    (out/'index.html').write_text(page,encoding='utf8')
    record=dict(format='map.supplied-course-files.v1',bundle=bundle.name,bundle_bytes=bundle.stat().st_size,
        bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),items=items)
    if bundle_url:record['bundle_url']=bundle_url
    if external_projects:record['additional_downloads']=external_projects
    (out/'manifest.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    return record

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-url',help='HTTPS release URL for the matching archive; omitted for a local/offline catalogue.')
    args=parser.parse_args()
    print(json.dumps(build(bundle_url=args.bundle_url),indent=2))
