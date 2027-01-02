import json,hashlib,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
from scripts.verify_humidity_annual import model,duct,ac4,build_config,check
house,water,mode=sys.argv[1].split('-')
raw=model(duct if house=='duct' else ac4,False)
raw['simulation']['coupling']['moist_enthalpy_enabled']=water=='wet'
for unit in raw['aircon']:
    if mode=='temp':
        unit['control_mode']='temperature_priority'
        if house=='ac4':unit['ac_spec'].pop('latent_method',None)
    unit['pre_rh']=60.
data=build_config(raw,output_path=None)
data['simulation']['log']['verbosity']=0
payload=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
print("INPUT",sys.argv[1],hashlib.sha256(payload).hexdigest(),flush=True)
def compute(label):
    exe=Path('binaries',label,'vtsimnx_solver').resolve()
    with tempfile.TemporaryDirectory() as work:
        d=Path(work)
        (d/'in.json').write_bytes(payload)
        subprocess.run([exe,'in.json','out.json'],cwd=d,check=True,stdout=subprocess.DEVNULL)
        out=d/'out.json'
        meta=json.loads(out.read_bytes())
        assert meta['status']=='ok' and meta['metrics']['solve_timesteps']==9168
        root=d/meta['artifact_dir']
        def read(name):
            x=np.fromfile(root/(name+'.f32.bin'),'<f4').reshape(9168,-1)[408:].astype(float)
            assert np.isfinite(x).all()
            return x
        power=read('aircon.power')
        op=read('aircon.operating_mode')
        reheat=read('aircon.reheat')
        t=read('thermal.temperature')
        sc=json.loads((root/'schema.json').read_text())['series']['thermal_temperature']['keys']
        rooms=sorted(set(u['set_node'] for u in data['nodes'] if u['type']=='aircon'))
        temp=t[:,[sc.index(r) for r in rooms]]
        assert np.min(power)>=0
        row=[label,power.sum()/1000,power[op==2].sum()/1000,reheat.sum()/1000,meta['metrics'].get('airflow_trial_rejected')]
        print('ENERGY',json.dumps(row),flush=True)
        if label=='strict' and mode=='humid':
            print('BALANCE',check(data,out),flush=True)
        return temp,power
c=compute('strict')
for label in ('before','old'):
    a=compute(label)
    print('DIFF',label,float(abs(a[0]-c[0]).max()),float(abs(a[1]-c[1]).max()),flush=True)
