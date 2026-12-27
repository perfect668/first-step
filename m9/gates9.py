"""Readable breakdown of the independent acceptance checks in each witness."""
from pathlib import Path
import json,zipfile,io,argparse,csv,math
from summary9 import HERE,readrows,GROUPS,TESTS

def table(data,cols):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=cols.split(),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    return f.getvalue().encode('utf8')

def gates(root,build=False):
    states=[];contacts=[];audits=[]
    settle=json.loads((HERE.parent/'m4/config.json').read_text('utf-8'))['settling']
    limits=('rms_mm_s','rms_extent_mm','max_extent_mm')
    with zipfile.ZipFile(root/'witness.zip') as z:
        for r in readrows(root/'episodes.csv'):
            name='/'.join(r[k] for k in ['test','key','group'])
            meta=json.loads(z.read(name+'/witness.json'))
            ep={k:r[k] for k in ['test','key','group']}
            for state,u in meta['states'].items():
                w=u['window']
                failed=[k for k in limits if w[k]>settle[k]]
                assert (not failed)==u['stable']==bool(int(r[state+'_stable']))
                states.append(dict(**ep,state=state,first=u['tick']-settle['window'],last=u['tick'],
                    wait_ticks=u['wait_ticks'],**w,stable=int(u['stable']),over_limit=' '.join(failed),
                    target_pct=r[state+'_pct'],target_ok=r[state+'_target'],safe=r[state+'_safe']))
            for c in meta['hits']:
                assert sum(c['phases'].values())==c['ticks']
                contacts.append(dict(**ep,parts=' '.join(c['links']),begin=c['start'],end=c['end'],
                    contact_ticks=c['ticks'],phase_counts=json.dumps(c['phases'],separators=(',',':'))))
            audit=meta['audit'];support=meta['support']
            assert len(meta['hits'])==int(r['hit_pairs'])
            assert sum(u['ticks'] for u in meta['hits'])==int(r['swept_hits'])
            bad=[k for k,v in support.items() if v['inside_frames']]
            assert int(bool(bad))==int(r['penetration'])
            audits.append(dict(**ep,passes=r['passed'],S0_ok=r['S0_safe'],S1_ok=r['S1_safe'],S2_ok=r['S2_safe'],
                 joint_margin_rad=min(audit['margin_rad']),speed_ratio_peak=audit['ratio_max'],
                 fk_mismatch=audit['max_full_fk_mismatch'],motion_error_m=audit['command_xyz_m'],
                 motion_error_rad=audit['command_angle_rad'],pin_error_m=audit['tracked_pin_error_m'],
                 intersecting_pairs=r['hit_pairs'],pair_ticks=r['swept_hits'],first_tick=r['first_hit'],
                 support_inside=' '.join(bad),**{k+'_gap_mm':v['min_plane_gap_mm'] for k,v in support.items()}))
    base='test key group '
    docs={'stability.csv':table(states,base+'state first last wait_ticks rms_mm_s max_mm_s rms_extent_mm max_extent_mm stable over_limit target_pct target_ok safe'),
          'intersections.csv':table(contacts,base+'parts begin end contact_ticks phase_counts'),
          'audit.csv':table(audits,base+'passes S0_ok S1_ok S2_ok joint_margin_rad speed_ratio_peak fk_mismatch motion_error_m motion_error_rad pin_error_m intersecting_pairs pair_ticks first_tick support_inside pad_gap_mm pillow_gap_mm rail_gap_mm body_gap_mm')}
    for file,content in docs.items():
        p=root/file
        if build:p.write_bytes(content)
        assert p.read_bytes()==content,file
    return states,contacts,audits

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',default=HERE/'evidence',type=Path)
    p.add_argument('--build',action='store_true')
    a=p.parse_args()
    print('GATES states, intersecting pairs, motion checks',*[len(x) for x in gates(a.folder,a.build)])
