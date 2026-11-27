"""Offline training-loss plots from saved epoch averages; no model evaluation."""
import argparse,csv,html,json,math,time
from pathlib import Path

MAIN={'stress','support','support_free','collision','online_witness','witness_replay'}
LABELS={'support':'Support-free','support_free':'Support-free','stress':'Stress alignment','collision':'Collision',
        'base':'Base alignment','anchor':'Base scalar anchor','gradient_norm':'Unit gradient',
        'online_witness':'Online collision witnesses','witness_replay':'Collision replay',
        'base_direction':'Base direction','base_scalar':'Base scalar','surface_direction':'Surface gradient',
        'input_curvature':'Curvature','gradient_variation':'Gradient variation','small_gradient':'Small-gradient penalty'}

def number(value):
    return float(value) if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) else None

def read_epochs(path):
    records=[];notes=[];segment=0;previous=None
    with Path(path).open(encoding='utf8') as stream:
        for line_no,line in enumerate(stream,1):
            try:row=json.loads(line)
            except ValueError:
                notes.append(f'Ignored incomplete/invalid log line {line_no}.');continue
            if row.get('event')!='train':continue
            epoch=number(row.get('epoch'))
            if epoch is None:continue
            if previous is not None and epoch<=previous:segment+=1
            previous=epoch
            raw={k:number(v) for k,v in row.get('raw',{}).items()}
            weights={k:number(v) for k,v in row.get('weights',{}).items()}
            weighted={k:number(v) for k,v in row.get('weighted',{}).items()}
            # Legacy five-axis logs contain raw components and effective weights.
            if not raw:
                config_path=Path(path).parent/'config.json'
                config=json.loads(config_path.read_text()) if config_path.is_file() else {}
                legacy={'stress':'stress_weight','support':'support_weight','base':'base_weight','anchor':'anchor_weight',
                    'collision':'collision_weight','orientation':'orientation_weight','variation':'variation_weight_effective',
                    'small_gradient':'small_gradient_weight_effective','curvature':'curvature_weight_effective',
                    'gradient_norm':'gradient_norm_weight_effective'}
                for key,weight_key in legacy.items():
                    if key not in row:continue
                    raw[key]=number(row[key]);weights[key]=number(row.get(weight_key,config.get(weight_key)))
                    weighted[key]=raw[key]*weights[key] if raw[key] is not None and weights[key] is not None else None
                notes.append('Legacy log: only recorded components/weights are shown; missing contributions are not invented.')
            total=number(row.get('total'))
            if 'learning_rate_used' not in row and 'learning_rate' in row:
                notes.append('Legacy learning-rate values may be post-scheduler; the learning rate used is not shown unless explicitly recorded.')
            records.append(dict(epoch=epoch,segment=segment,total=total,raw=raw,weights=weights,weighted=weighted,
                learning_rate=number(row.get('learning_rate_used')),phase=row.get('phase','main')))
    if not records:raise ValueError('No completed training epochs in '+str(path))
    return records,list(dict.fromkeys(notes))

def annotations(records):
    markers=[];previous=None
    for row in records:
        if previous is not None and previous['segment']==row['segment']:
            events=[]
            if row['learning_rate']!=previous['learning_rate']:events.append('Learning rate changed')
            if row['phase']!=previous['phase']:events.append('Training phase changed')
            for name,value in row['weights'].items():
                old=previous['weights'].get(name)
                if value is not None and old is not None and value!=old:
                    events.append(f'{LABELS.get(name,name)} weight: {old:g} → {value:g}')
            if events:markers.append(dict(epoch=row['epoch'],segment=row['segment'],label='; '.join(events)))
        previous=row
    return markers

def active_names(records):
    names=set()
    for row in records:
        for name,value in row['raw'].items():
            weight=row['weights'].get(name)
            if (weight is not None and weight!=0) or (weight is None and value is not None and value!=0):names.add(name)
    return sorted(names,key=lambda n:(n not in MAIN,n))

HTML='''<!doctype html><meta charset="utf-8"><title>Optimization losses</title>
<style>body{font:15px system-ui;max-width:1100px;margin:28px auto;padding:0 20px;color:#182435;background:#f7f9fc}svg{width:100%;height:auto;background:white;border:1px solid #dde3ec;border-radius:7px}label{display:inline-block;margin:6px 14px 6px 0}button,select{font:inherit;padding:5px} .note{color:#536277}h2{font-size:18px}#legend{padding:8px;background:white}a{color:#175ba0}</style>
<h1>Optimization losses versus epoch</h1><p class="note">Epoch means over optimizer steps. Raw losses and weighted contributions have different meanings and scales. Weight ramps can increase total loss even while raw errors improve. These are training losses, not independent printability validation.</p>
<p><a href="losses.csv">Download CSV</a> · <a href="losses.png">PNG overview</a> · <a href="losses.json">Plot data</a></p>
<label>Training segment <select id="segment"></select></label><label><input id="log" type="checkbox">Symmetric logarithmic scale</label><label><input id="marks" type="checkbox" checked>Weight/LR change markers</label>
<div id="legend"></div><h2>Total objective</h2><svg id="total" viewBox="0 0 1000 230"></svg><h2>Raw selected losses</h2><svg id="raw" viewBox="0 0 1000 290"></svg><h2>Weighted contributions to the total</h2><svg id="weighted" viewBox="0 0 1000 290"></svg><p id="status" class="note"></p><div id="notes" class="note"></div>
<script id="data" type="application/json">@DATA@</script><script>
const D=JSON.parse(document.getElementById('data').textContent),S=document.getElementById('segment'),L=document.getElementById('legend'),C=['#2463ad','#e77e22','#218b61','#bd3861','#7751ac','#168fa5','#79644c','#5989ba','#c576ac','#6b8c36','#535f76','#ad4533'];
const segs=[...new Set(D.records.map(r=>r.segment))];segs.forEach(s=>{let o=document.createElement('option');o.value=s;o.textContent=String(s+1);S.append(o)});S.value=segs.at(-1);
const chosen=new Set(D.names.filter(n=>D.main.includes(n)));if(!chosen.size)D.names.forEach(n=>chosen.add(n));
D.names.forEach((n,i)=>{let label=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.checked=chosen.has(n);c.onchange=()=>{c.checked?chosen.add(n):chosen.delete(n);draw()};label.style.color=C[i%C.length];label.append(c,document.createTextNode(' '+(D.labels[n]||n.replaceAll('_',' '))));L.append(label)});
const make=(svg,tag,attrs={},text='')=>{let e=document.createElementNS('http://www.w3.org/2000/svg',tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));e.textContent=text;svg.append(e);return e};
function chart(id,rows,keys){let svg=document.getElementById(id);svg.replaceChildren();let H=id==='total'?230:290,transform=v=>document.getElementById('log').checked?Math.sign(v)*Math.log10(1+Math.abs(v)/1e-8):v;
let val=(r,k)=>id==='total'?r.total:r[id][k],vals=rows.flatMap(r=>keys.map(k=>val(r,k))).filter(v=>v!==null&&Number.isFinite(v)),xs=rows.map(r=>r.epoch),xmin=Math.min(...xs),xmax=Math.max(...xs),lo=vals.length?Math.min(0,...vals.map(transform)):0,hi=vals.length?Math.max(...vals.map(transform)):1;if(hi===lo)hi=lo+1;
let x=v=>75+(v-xmin)/Math.max(1,xmax-xmin)*905,y=v=>H-38-(transform(v)-lo)/(hi-lo)*(H-65);
make(svg,'path',{d:`M75 20V${H-38}H980`,fill:'none',stroke:'#a8b2c2'});[0,.25,.5,.75,1].forEach(t=>{let yy=H-38-t*(H-65);make(svg,'line',{x1:75,x2:980,y1:yy,y2:yy,stroke:'#edf0f5'});make(svg,'text',{x:70,y:yy+4,'text-anchor':'end','font-size':11},(document.getElementById('log').checked?Math.sign(lo+t*(hi-lo))*1e-8*(10**Math.abs(lo+t*(hi-lo))-1):(lo+t*(hi-lo))).toPrecision(3))});
make(svg,'text',{x:500,y:H-7,'text-anchor':'middle','font-size':12},'Epoch');make(svg,'text',{x:75,y:H-20,'font-size':11},String(xmin));make(svg,'text',{x:980,y:H-20,'text-anchor':'end','font-size':11},String(xmax));
if(document.getElementById('marks').checked)D.markers.filter(m=>m.segment==S.value).forEach(m=>{let line=make(svg,'line',{x1:x(m.epoch),x2:x(m.epoch),y1:20,y2:H-38,stroke:'#8d9ab0','stroke-opacity':.25});make(line,'title',{},m.label)});
keys.forEach(k=>{let d='',started=false;rows.forEach(r=>{let v=val(r,k);if(v===null||!Number.isFinite(v)){started=false;return}d+=(started?'L':'M')+x(r.epoch)+' '+y(v);started=true});make(svg,'path',{d,fill:'none',stroke:id==='total'?'#182435':C[D.names.indexOf(k)%C.length],'stroke-width':2});if(rows.length<=3)rows.forEach(r=>{let v=val(r,k);if(v!==null&&Number.isFinite(v))make(svg,'circle',{cx:x(r.epoch),cy:y(v),r:3,fill:id==='total'?'#182435':C[D.names.indexOf(k)%C.length]})})});if(!vals.length)make(svg,'text',{x:110,y:80,fill:'#667'},'No recorded values selected');}
function draw(){let rows=D.records.filter(r=>r.segment==S.value),keys=D.names.filter(n=>chosen.has(n));chart('total',rows,['total']);chart('raw',rows,keys);chart('weighted',rows,keys);let last=rows.at(-1);document.getElementById('status').textContent=`${rows.length} recorded epochs. Last total: ${last.total??'missing'}. Learning rate used: ${last.learning_rate??'not recorded'}. Phase: ${last.phase}.`;}
S.onchange=draw;document.getElementById('log').onchange=draw;document.getElementById('marks').onchange=draw;D.notes.forEach(n=>{let p=document.createElement('p');p.textContent=n;document.getElementById('notes').append(p)});draw();
</script>'''

def json_for_html(data):
    return json.dumps(data,allow_nan=False).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')

def write_report(metrics,output):
    started=time.perf_counter();records,notes=read_epochs(metrics);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    names=active_names(records);markers=annotations(records)
    data=dict(format='map.optimization-loss-plots.v1',source=str(Path(metrics).resolve()),records=records,names=names,
        labels=LABELS,main=sorted(MAIN),markers=markers,notes=notes)
    (output/'losses.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    columns=['segment','epoch','total','learning_rate','phase']+[f'{kind}.{name}' for kind in ('raw','weighted','weights') for name in names]
    with (output/'losses.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in records:
            flat={key:row[key] for key in columns[:5]}
            flat.update({f'{kind}.{name}':row[kind].get(name) for kind in ('raw','weighted','weights') for name in names});writer.writerow(flat)
    # Matplotlib's object-oriented Agg path never creates a GUI or alters Qt.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator
    fig=Figure(figsize=(11,10),layout='constrained');FigureCanvasAgg(fig)
    axes=fig.subplots(4,1);latest=[r for r in records if r['segment']==records[-1]['segment']]
    colors=['#2463ad','#e77e22','#218b61','#bd3861','#7751ac','#168fa5','#79644c','#5989ba','#c576ac','#6b8c36','#535f76','#ad4533']
    axes[0].plot([r['epoch'] for r in latest],[r['total'] for r in latest],color='#182435',label='Total',marker='o' if len(latest)<=3 else None,markersize=3)
    axes[0].set_title('Total objective — latest training segment')
    groups=[([n for n in names if n in MAIN],'raw','Raw main objectives'),(names,'weighted','Weighted contributions'),([n for n in names if n not in MAIN],'raw','Raw regularization / constraints')]
    for ax,(keys,kind,title) in zip(axes[1:],groups):
        for name in keys:
            ax.plot([r['epoch'] for r in latest],[r[kind].get(name) if r[kind].get(name) is not None else float('nan') for r in latest],label=LABELS.get(name,name.replace('_',' ')),color=colors[names.index(name)%len(colors)],marker='o' if len(latest)<=3 else None,markersize=3)
        ax.set_title(title);ax.set_yscale('symlog',linthresh=1e-8)
        values=[r[kind].get(name) for r in latest for name in keys if r[kind].get(name) is not None]
        if values and min(values)>0 and max(values)/min(values)<10:ax.set_yscale('linear')
        if keys:ax.legend(fontsize=7,loc='upper left',ncol=min(4,len(keys)))
        else:ax.text(.5,.5,'No enabled terms recorded',ha='center',transform=ax.transAxes)
    for ax in axes:
        ax.set_xlabel('Epoch');ax.set_ylabel('Loss');ax.grid(alpha=.18)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,min_n_ticks=2));ax.tick_params(labelsize=9)
        # Full marker descriptions remain in the interactive report/JSON.
        for mark in [m for m in markers if m['segment']==records[-1]['segment']][:20]:ax.axvline(mark['epoch'],alpha=.12,color='gray')
    fig.suptitle('Training losses — raw versus weighted (symlog for wide ranges)',fontsize=13)
    fig.savefig(output/'losses.png',dpi=140)
    payload=json_for_html(data)
    page=output/'report.html';page.write_text(HTML.replace('@DATA@',payload),encoding='utf8')
    return dict(report=str(page.resolve()),csv=str((output/'losses.csv').resolve()),png=str((output/'losses.png').resolve()),
                epochs=len(records),segments=records[-1]['segment']+1,seconds=time.perf_counter()-started)

def report_job(folder,axes):
    """Resolve the worker's exact metrics path; plotting never masks training errors."""
    folder=Path(folder)
    try:
        if axes==5:
            from MultiAxisFieldGenerator.cli import load_job
            config,_=load_job(folder/'job.json',action='train');metrics=Path(config['output'])/'metrics.jsonl'
        else:
            bridge=json.loads((folder/'bridge.json').read_text());run=folder/bridge['run_directory']
            manifest=json.loads((run/'pipeline_manifest.json').read_text());metrics=Path(manifest['paths']['output_checkpoint']).parent/'training_metrics.jsonl'
        if not metrics.is_file():return None
        result=write_report(metrics,folder/'optimization')
        print('Optimization loss plots: '+result['report'],flush=True)
        return result
    except Exception as error:
        print(f'[Loss plots warning] Could not generate plots: {error}',flush=True);return None

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metrics',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();print(json.dumps(write_report(args.metrics,args.output or args.metrics.parent/'optimization'),indent=2))
