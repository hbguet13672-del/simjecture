"""Read-only control; revised advice 8b16585b46904fa4994da1bca729d90e.
Parent exp_d7c71b5f41d373c7d6c308eb; original recovered_data_audit budget unchanged.
"""
import json, zipfile, xml.etree.ElementTree as ET, re
from pathlib import Path
import openpyxl
from openpyxl.formula.translate import Translator
manifest=json.loads(Path('figshare_30860120/DOWNLOAD_MANIFEST_FULL.json').read_text())
ent=next(x for x in manifest['files'] if x['id']==60402971)
p=Path('figshare_30860120')/ent['local_path']
ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with zipfile.ZipFile(p) as z:
 xml=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
 cells={c.attrib['r']:c for c in xml.findall('.//s:sheetData/s:row/s:c',ns)}
 anchors={c.find('s:f',ns).attrib['si']:(coord,c.find('s:f',ns)) for coord,c in cells.items() if c.find('s:f',ns) is not None and c.find('s:f',ns).attrib.get('t')=='shared' and c.find('s:f',ns).text}
f=openpyxl.load_workbook(p,data_only=False);v=openpyxl.load_workbook(p,data_only=True)
rows=[]
for coord in ['I12','I16']:
 c=cells[coord];fo=c.find('s:f',ns);ac,af=anchors[fo.attrib['si']]
 expanded=Translator('='+af.text,origin=ac).translate_formula(coord)
 n=int(re.search(r'\d+',coord).group());recomputed=sum(float(v.active[f'{col}{n}'].value or 0) for col in 'FGH')
 cache=float(c.find('s:v',ns).text)
 rows.append({'file_id':60402971,'sheet':f.active.title,'cell':coord,'shared_node_attributes':dict(fo.attrib),'shared_node_text':fo.text,'anchor':ac,'anchor_attributes':dict(af.attrib),'anchor_formula':af.text,'translated_formula':expanded,'openpyxl_formula':f.active[coord].value,'xml_cache_ns':cache,'openpyxl_cache_ns':v.active[coord].value,'independent_sum_ns':recomputed,'cache_difference_ns':abs(recomputed-cache),'formula_match':expanded==f.active[coord].value,'meaning':'共享公式表示差异；数值缓存检查与实验延迟准确度是不同问题。','uncertainty':'未提供实验误差；未据缓存精度构造延迟误差。'})
prior=json.loads(Path('constraint_control.json').read_text())
r={'advice_ref':'8b16585b46904fa4994da1bca729d90e','parent_experiment':'exp_d7c71b5f41d373c7d6c308eb','stage':'exploration','checks':rows,'representation_mismatches_preserved':prior['cell_mismatches'],'expanded_formula_mismatches':sum(not x['formula_match'] for x in rows),'max_cache_difference_ns':max(x['cache_difference_ns'] for x in rows),'routes':prior['routes'],'discriminating_constraint':False,'planning_exit':'blocked','scope':'仅检查已选定来源中的约束可用性；211个文件已完整性核验，不声称全部已物理解读。','failures_retained':['exp_4890ee4e3de87d759af9fff7','exp_b642334205466f5f6662fa8e'],'physical_decision':'两路线缺必要映射，不发起后续物理比较；不把资料缺口解释为物理证伪。'}
Path('shared_formula_control.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
print(json.dumps({k:r[k] for k in ['expanded_formula_mismatches','max_cache_difference_ns','planning_exit']}))
