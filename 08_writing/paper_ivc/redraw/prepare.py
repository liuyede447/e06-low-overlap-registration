import json,yaml,hashlib,shutil
from pathlib import Path
E=Path('../../../06_experiments')
a='2026-12-11_registration-accept/results/'
k='2026-12-13_k-dose/results/'
paths={'v2':a+'v2/result.json','kit':a+'kitti/check.json','curves':k+'kstar_curves.json','dose':k+'k_dose.json','pairs':k+'pairs_k.csv','four':'2026-12-13_positive-evidence/results/p03_four.json','v4':'2026-12-12_scenefun3d-validation/results/result.json','method':'2026-12-10_candidate-funnel/src/method.py','dense':'2026-12-10_candidate-funnel/src/dense.py'}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest={}
for id,p in paths.items():
 f=E/p
 file=id+f.suffix
 manifest[file]=[p,sha(f)]
 if f.suffix!='.py':shutil.copyfile(f,'data/'+file)
assert manifest['v4.json'][1]=='991c456e76194e07aeb8a64cf9292581befd112c2fafadfd58d6eba38a37a47b'
assert manifest['v2.json'][1]=='d20319d93503019f95d4c0a9951c2fff1cbdbefc23567da79ed2624be27e5c39'
Path('sources.json').write_text(json.dumps(manifest,indent=2))
p=json.load(open('assets/paper-palette.yaml'))
p.update(palette_id='E06-ivc-01',paper_id='ivc-e06',status='frozen')
S=p['semantic'];S.update(accent='#154DB4',secondary='#A34A09',success='#00736D',warning='#A34A09',neutral='#526579',muted='#465B70',stroke='#D7DFE7')
p['chart_roles'].update(ours=S['accent'],strong_baseline=S['secondary'],other_baselines=S['neutral'],positive=S['success'],uncertainty=S['stroke'])
Path('paper-palette.yaml').write_text(json.dumps(p,indent=2))
items=[
('fig1_pipeline',180,'Schematic','E06 refines every shortlisted pose before ranking it with sparse and dense evidence.','T0 support, T1 overlap and conflict','method dense'),
('fig4_public',180,'Paired forest','V2 gains depend on the comparator and its inputs.','Zero difference, percentage points','v2'),
('fig5_kitti',88,'Aligned small multiples','Across the three distance bands the order of methods changes.','0 to 100 percent success','kit'),
('fig2_kstar',180,'Logistic curves with interval strip','The two dense rules reach 90% with fewer true matches than support alone.','90% probability','curves'),
('fig3_same_info',88,'Forest','The contrast against same-pool hard filtering varies across splits.','Zero difference','four v2 v4'),
('fig6_failure_map',180,'Bars and aligned count matrix','Low match counts coincide with missing hypotheses.','Row denominators and first-loss counts','dose pairs'),
('graphical_abstract',130,'Schematic and interval plot','Dense evidence reduces the fitted k threshold in the injected pool.','90% selection threshold','curves method dense')]
for name,w,typ,claim,anchor,src in items:
 d=yaml.safe_load(open('assets/figure-contract.yaml'))
 d.update(claim=claim,five_second_takeaway=claim,audience='3D registration researchers',figure_archetype=typ,comparison_objects=anchor.split(', '),reading_order='Left to right, then down',caption_draft=claim)
 d['venue'].update(name='IVC',target_width_mm=w,layout='double-column' if w==180 else 'single-column' if w==88 else 'graphical abstract')
 d['paper_palette'].update(status='frozen',palette_id=p['palette_id'],sha256=sha(Path('paper-palette.yaml')))
 d['visual_anchor'].update(type=typ,label=anchor)
 d['evidence'].update(data_sources=src.split(),metrics=[anchor],uncertainty='Use archived intervals where available')
 d['semantic_encodings'].update(color=p['chart_roles'],shape={'observations':'hollow markers','estimate':'solid marker'},line_style={'interval':'horizontal'})
 d['provenance'].update(data='sources.json',visual_elements='Original vector geometry, illustrative room, no external icons')
 d['drawio'].update(enabled=True,editable_source=name.replace('_','-')+'.drawio')
 d['accessibility'].update(grayscale_redundancy='marker, label or position',color_vision_strategy='direct values and shapes')
 d['deliverables'].update(editable_source='draw.py',vector_master=name+'.svg',pdf_master=name+'.pdf',png_preview=name+'.png',drawio_source=d['drawio']['editable_source'])
 Path('assets/'+name+'.yaml').write_text(yaml.safe_dump(d,sort_keys=False))

