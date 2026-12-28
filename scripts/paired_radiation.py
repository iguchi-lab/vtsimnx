import hashlib,json
from unittest.mock import patch
import numpy as np
from app.builder import builder
from scripts.old_heat import build_heat_generation_branches as old
from scripts.verify_tokyo_matrix import prepare

def generate(weather,system,grade,gap):
    fn=builder.build_heat_generation_branches
    model={}
    sums={}
    for key,impl in [('base',old),('head',fn)]:
        def capture(**kwargs):
            src=kwargs["raw_config"]["heat_source"]
            expected=sum(np.asarray(s["generation_rate"],float)*s["radiation"] for s in src)
            total=sum(np.asarray(s["generation_rate"],float) for s in src)
            sums[key]=(expected,total)
            return impl(**kwargs)
        with patch.object(builder,'build_heat_generation_branches',capture):
            model[key]=prepare(weather,system,grade,gap)
    b,h=model['base'],model['head']
    for x,y in zip(sums['base'],sums['head']):
        np.testing.assert_array_equal(x,y)
    expected,total=sums['head']
    assert len(expected)==9168
    stats={}
    stripped=[]
    for key,m in model.items():
        branches=m["thermal_branches"]
        rad=[t for t in branches if t.get('subtype')=='internal_radiation']
        conv=[t for t in branches if t.get('subtype')=='internal_convection']
        emitted=sum(np.asarray(t['heat_generation'],float) for t in rad)
        direct=sum(np.asarray(t['heat_generation'],float) for t in conv)
        if key=='head':
            np.testing.assert_allclose(emitted,expected,rtol=1e-12,atol=1e-9)
            np.testing.assert_allclose(emitted+direct,total,rtol=1e-12,atol=1e-9)
        stats[key]=dict(branches=len(rad),rad_kWh=float(emitted[408:].sum()/1000),
                        conv_kWh=float(direct[408:].sum()/1000),max_W=float(abs(emitted-expected).max()))
        clean=[dict(t,heat_generation=None,comment=t['comment'].split(' (area_fraction=')[0])
               if t.get('subtype')=='internal_radiation' else t for t in branches]
        stripped.append(hashlib.sha256(json.dumps(dict(m,thermal_branches=clean),ensure_ascii=False,allow_nan=False).encode()).hexdigest())
    assert stripped[0]==stripped[1]
    stats['common']=stripped[0]
    print('SOURCE_CHECK',stats,flush=True)
    return model,stats
