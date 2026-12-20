"""Verify frozen sampling, archives, budgets, response matrices and phase diagnostics."""
from score18 import *
from mechanism import raw
from rules import maps
from run18 import stamp18,signature17,budget
from holdout import version,captions18
import datetime

def audit(hold):
    group='holdout' if hold else 'development'
    dest=T/group
    info=read(dest/'summary.json')
    lock=read(R/'locked.json')
    assert lock['design']==sha((R/'design.json').read_bytes()) and lock['inputs']==sha((R/'selection.json').read_bytes())
    assert lock['development']==sha((T/'development/totals.csv').read_bytes())
    sig=version() if hold else stamp18()
    arms=lock['arms'] if hold else list(D['arms'])
    scenes=HOLDS if hold else D['sources']
    assert info['scenes']==scenes and info['arms']==arms
    table=rows(dest/'totals.csv')
    videos=rows(dest/'videos.csv')
    pairs=rows(dest/'pairs.csv')
    assert len(videos)==2*len(pairs)==len(scenes)*len(arms)*2
    assert len(rows(dest/'frames.csv'))==17*len(videos)
    assert len(rows(dest/'energy.csv'))==info['new']
    assert len(rows(dest/'steps.csv'))==20*info['new']
    if not hold:
        scores=[dict(mode=r['mode'],**{k:float(r[k]) for k in
               ['both','joint','both_margin','clipped_worst','Gmin']}) for r in table]
        assert select(scores)==lock['arms']
        assert len(rows(dest/'replays.csv'))==100
    else:
        assert len(rows(dest/'phases.csv'))==15
        assert set(x['seq'] for x in read(R/'selection.json')).isdisjoint([0,9,11,15,18,19,20])
        assert len({x['seq'] for x in read(R/'selection.json')})==5
    n=0
    count=0
    stats=[]
    for s in scenes:
        directory=OUT/s
        prep=[read(f) for f in directory.glob('prep_*.json')]
        assert len(prep)>=1 and all(x['stamp']==sig for x in prep)
        ref=prep[0]
        x=load(folder(s)/'src.npy')
        lab=np.load(folder(s)/'labels.npy')
        masks=np.load(directory/'maps.npz')
        assert digest(x)==ref['source']
        assert set(masks.files)==set(ref['masks'])
        for k in masks.files:
            m=masks[k]
            assert m.shape==(1,1,5,32,56) and m.min()>=0 and m.max()<=1 and digest(m)==ref['masks'][k]
        if hold:
            meta=read(folder(s)/'source.json')
            assert meta['labels']==digest(lab) and meta['source']==digest(x)
            assert digest(raw(s))==ref['raw'] and len(meta['frames'])==17
            assert NAME[s]==meta['ab']
            cue=read(R/'prompts.json')[s]
            side=cue['side']
            assert ref['words']==captions18(cue) and cue['rgb']==digest(x)
            assert (lab==meta['ab'][0]).mean()>.01 and (lab==meta['ab'][1]).mean()>.01
        else:
            old=read(Z/'results'/s/'TextA.json')
            assert old['stamp']==signature17() and ref['text']==old['text']
            assert ref['raw']==old['prior'] and ref['control']==old['control']
            assert read(directory/'Full_replay.json')['rgb']==read(Z/'results'/s/'Full.json')['rgb']
            side='right' if 'right' in read(P/'round15/design.json')['records'][s][1] else 'left'
            mask=np.load(OLD.parent/'results'/(s+'_42')/'cache.npz')['mask']
            assert digest(mask)==ref['legacy']
            assert np.array_equal(mask.repeat(2,-1).repeat(2,-2).reshape(1,1,5,32,56),masks['H'])
        for k,val in maps(raw(s),side).items():assert np.array_equal(val,masks[k][0,0])
        ref0=read(path(s,'VAE').with_suffix('.json'))
        assert ref0['latent']==ref['latent']
        vae=C(rgb(s,'VAE'))
        for mode in arms:
            data={}
            for req in 'AB':
                arm=mode+req
                f=path(s,arm)
                u=read(f.with_suffix('.json'))
                for k in ['source','control','latent','seed','noise','scene','text']:assert u[k]==ref[k]
                assert u['seed']==42 and u['nfe']==(57 if mode.startswith('C') else 38)
                assert u['standalone']==budget(mode) and len(u['trace'])==20
                if hold or mode!='B0':
                    assert u['stamp']==sig and u['arm']==arm and u['masks']==ref['masks']
                    for i,t in enumerate(u['trace']):
                        assert t['i']==i and t['drive']>0 and t['dt']<0 and np.isfinite(t['delta'])
                        if mode in ('C3','C4'):assert abs(t['injected']/t['drive']-1)<1.e-6
                        if mode in ('B4','B5','B6'):
                            assert t['identity_error']<1.e-6 and t['max_frame_error']<1.e-6
                            assert t['cost_before']>=t['cost_after']-1.e-6
                    count+=1
                else:assert u['stamp']==signature17() and u['arm']=='Text'+req
                y=C(rgb(s,arm))
                g=y-vae
                data[req]=next(v for v in videos if v['scene']==s and v['arm']==arm)
                a=data[req]
                assert int(a['target'])==NAME[s][int(req=='B')]
                for idx,k in zip(NAME[s],'AB'):
                    assert abs(float(a['G_'+k])-g[lab==idx].mean())<1.e-10
                good=float(a['R'])>0 and float(a['G'])>=.05 and float(a['PSNR'])>=15 and float(a['worst_margin'])>=.02
                assert good==(a['joint']=='True')
                assert float(a['foil_abs_G'])+1.e-12>=abs(float(a['foil_G']))
            row=next(v for v in pairs if v['scene']==s and v['mode']==mode)
            assert abs(float(row['WorstBinding'])-min(float(data[k]['margin']) for k in 'AB'))<1.e-9
            assert (row['both']=='True')==all(data[k]['joint']=='True' for k in 'AB')
        stats.extend(read(f) for f in directory.glob('*.json'))
    n=sum(u['nfe'] for u in stats)
    assert count==info['new']==(30 if hold else 100)
    assert n==info['nfe']==sum(int(x['nfe']) for x in rows(dest/'costs.csv'))
    assert abs(info['seconds']-sum(u['seconds'] for u in stats))<1.e-4
    if hold:
        assert min(datetime.datetime.fromisoformat(v['finished']) for v in stats)>datetime.datetime.fromisoformat(lock['created'])
    print(group,'verified',len(pairs),'pairs',count,'new',n,'NFE')
    return dict(group=group,stamp=sig,frames=len(videos)*17,pairs=len(pairs),new=count,nfe=n)

if __name__=='__main__':
    assert len(rows(R/'diagnosis/signals.csv'))==120 and len(rows(R/'diagnosis/response.csv'))==15
    assert len(rows(R/'diagnosis/replay.csv'))==5
    audit_records=[audit(False)]
    if '--development' not in sys.argv:
        audit_records.append(audit(True))
        write(T/'audit.json',audit_records)
