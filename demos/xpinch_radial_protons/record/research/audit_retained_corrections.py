"""One retained-output audit under global_5f6047e44c57ca94f10e13b5; no solver imports or integration."""
import json,hashlib,math
from pathlib import Path
import numpy as np
files=['analyze_fixed_voltage.py','fixed_voltage_findings.json','voltage_inputs/voltage_controls.json','voltage_inputs/voltage_traces.npz','data_audit.json','constraint_control.json','shared_formula_control.json','finite_gap_gate.json','RESULTS.md']
hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
load=lambda p:json.loads(Path(p).read_text())
f=load('fixed_voltage_findings.json'); c=load('voltage_inputs/voltage_controls.json');old=load('data_audit.json');co=load('constraint_control.json');sh=load('shared_formula_control.json');gate=load('finite_gap_gate.json');tr=np.load('voltage_inputs/voltage_traces.npz')
source=Path('analyze_fixed_voltage.py').read_text()
assert 'kr=REST*ux*ux/(gamma+1);kz=REST*uz*uz/(gamma+1)' in source
rest=1.67262192595e-27*299792458.**2/(1e6*1.602176634e-19)
parts=[]
for row in f['rows']:
 key=f"case{row['case_id']}_V{row['voltage_mv']}";state=tr[key+'_state'];ux,uz=state[2],state[3];g=np.sqrt(1+ux*ux+uz*uz)
 kr=rest*ux*ux/(g+1);kz=rest*uz*uz/(g+1);K=rest*(ux*ux+uz*uz)/(g+1)
 parts.append(dict(case_id=row['case_id'],voltage_mv=row['voltage_mv'],end_kr_error_mev=float(abs(kr[-1]-row['kr_mev'])),end_kz_error_mev=float(abs(kz[-1]-row['kz_mev'])),max_partition_sum_error_mev=float(np.max(abs(kr+kz-K)))))
zeros=[]
for z in c['zero_e_checks']:
 zeros.append(dict(case_id=z['case_id'],parent_voltage_mv=z['parent_voltage_mv'],initial_energy_mev=z['initial_energy_mev'],dop_event=z['dop']['event'],dop_time_ns=z['dop']['end_ns'],dop_energy_mev=z['dop']['energy_mev'],dop_wz_mev=z['dop']['wz_mev'],dop_wr_mev=z['dop']['wr_mev'],boris_event=z['boris']['event'],boris_time_ns=z['boris']['end_ns'],boris_energy_mev=z['boris']['energy_mev'],boris_wz_mev=z['boris']['wz_mev'],boris_wr_mev=None,boris_wr_note='未独立存储Wr；指定Er=0，不补造测量值',energy_drift_mev=z['energy_drift_mev']))
assert len(zeros)==6 and sum(z['dop_event']=='lower_aperture' for z in zeros)==2
assert old['discriminating_constraint'] is True and co['prior_discriminating_constraint'] is True and co['discriminating_constraint'] is False and sh['discriminating_constraint'] is False
routes=sh['routes'] if 'routes' in sh else sh.get('downstream_routes',[])
corrections=[dict(original='K_i=p_i v_i/(gamma+1)',source='analyze_fixed_voltage.py and fixed_voltage_findings.json; exp_68a393d4294903ed87111701',corrected='K_i=mc^2 u_i^2/(gamma+1)=gamma p_i v_i/(gamma+1), since p_i=mc u_i and v_i=c u_i/gamma',effect='仅注释有误；所存数值与正确实现相符，无需更正。可加分量是坐标分配约定，不是分量电功。'),dict(original='全部同B零Ez控制在1ns未首逃逸',source='voltage_inputs/voltage_controls.json zero_e_checks; exp_66c29cf430cff670f88fbd70',corrected='case1/5在1ns超时；case229在0.186396642231ns(DOP853)、0.186396642380ns(Boris)经下轴孔。每例只支持截至实际停止时的约10eV及零电功。',effect='撤回全体1ns域内存活叙述；controls_pass=true保留，能量守恒/首事件一致不等于边界存活。'),dict(original='discriminating_constraint=true',source='data_audit.json exp_14db772b885bb52da18d2316 -> constraint_control.json exp_d7c71b5f41d373c7d6c308eb -> shared_formula_control.json exp_990cdf121174b3599543b59e',corrected='后继明确supersede为false。已查内容未建立有标定局域场映射或实际诊断配准。共享公式读取修复不提供物理时序误差。',effect='撤回机制判别信用；211文件完整性核验与已查子集物理解释范围分开，炮号/标定/延迟适用性冲突保留。'),dict(original='将径向中断胜出及轴向不足称原始问题，或把缺乏支持当反驳',source='RESULTS.md及global_5f6047e44c57ca94f10e13b5',corrected='原始目标是检验竞争解释、自洽复现和独立预测；存储main_proposition仅为待检验候选。',effect='四项原始目标仍insufficient；对候选的中性支持/反驳分值不构成物理裁决。')]
r=dict(global_plan='global_5f6047e44c57ca94f10e13b5',plan='note_42009b49b549436486167523',advice_ref='3e3518e3e7db4f8c85fdfbdc61cc7852 revise',source_sha256=hashes,corrections=corrections,partition_checks=parts,max_partition_sum_error_mev=max(p['max_partition_sum_error_mev'] for p in parts),max_stored_partition_error_mev=max(max(p['end_kr_error_mev'],p['end_kz_error_mev']) for p in parts),stored_numbers_require_correction=False,zero_e_checks=zeros,zero_e_count=len(zeros),zero_e_lower_aperture_count=2,zero_e_timeout_count=4,controls_pass_preserved=c['controls_pass'],discriminating_constraint=False,source_scope=co['source_inventory'],physical_gates_pass=gate['all_gates_pass'],gate_details=gate['gates'],routes=routes,qualified_selfgenerated_detector_bridge=False,original_goal_status={k:'insufficient' for k in ['reproduce','discriminate','rivals','predict']},scientific_holds_released=False,new_solver_execution=False,budget_reset=False,interpretation='给定场轴向功近径向逃逸保留为条件存在性；实验可达性、自洽生成及探测桥未建立，不证伪实验机制。')
Path('retained_corrections.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
lines=['# 保留输出纠错审计','', '原始证据不改写；本表及JSON给出更正与supersession。独立评估前不解除hold。','', '|原断言|已检来源|更正|信用影响|','|---|---|---|---|']
for x in corrections:lines.append('|'+ '|'.join(x[k] for k in ['original','source','corrected','effect'])+'|')
lines+=['','正确动能分配：$K_i=mc^2u_i^2/(\\gamma+1)=\\gamma p_iv_i/(\\gamma+1)$。$K=\\sum_iK_i$为坐标分配约定；方向电功仍须$q\\int E_i v_i dt$。','','|case|原电压标签MV|DOP首事件|t/ns|K/MeV|Wz,Wr/MeV|Boris首事件|t/ns|K/MeV|Wz/MeV|','|---|---|---|---|---|---|---|---|---|---|']
for z in zeros:lines.append(f"|{z['case_id']}|{z['parent_voltage_mv']}|{z['dop_event']}|{z['dop_time_ns']:.15g}|{z['dop_energy_mev']:.17g}|{z['dop_wz_mev']},{z['dop_wr_mev']}|{z['boris_event']}|{z['boris_time_ns']:.15g}|{z['boris_energy_mev']:.17g}|{z['boris_wz_mev']}|")
lines+=['','Boris Wr未独立存储；Er=0是模型定义。两个原电压标签在去Ez后对应相同控制设置，不是独立物理重复。',f"所存分配数值最大差 {r['max_stored_partition_error_mev']:.5g} MeV；全时序分量和最大残差 {r['max_partition_sum_error_mev']:.5g} MeV。仅代数/存储复核，不增加物理时长。",'','3.3MV case1保留K=3.298747205MeV、Wz=3.298737205MeV、Wr=0、76.946778°、0.234746490ns条件见证。连续解析场无PIC网格；轴对称u_phi=0缺失方位模；锥面是损失面而非已求解的真实导体边界。数值误差不等于实验误差。','', '3MV在原高斯尾场延拓下仍缺至少0.150371855MeV；3.15MeV仅为3366指定膜层的入射必要能量。3.3MV是指定输入，不能作为独立预测。','', '已有finite_gap_gate及两条来源路线均未提供合格自生场与探测桥。PIC完整残差/干预耦合限制保留；资料字节恢复不证实局域物理映射。原四项目标均insufficient，优先实际供能、局域极性/路径功/持续时间及真实回流和探测映射的新约束。','', '本审计仅属既有综合分配，不重置原2800秒累计周期、已关闭分配或独立review状态，保持900秒报告余量。']
Path('RETAINED_CORRECTIONS.md').write_text('\n'.join(lines)+'\n')
