"""Run every notebook cell in a fresh IPython process and capture rich output."""
from pathlib import Path
import contextlib, io, json, traceback
import nbformat
from IPython.core.interactiveshell import InteractiveShell

ROOT=Path(__file__).resolve().parents[3]
path=ROOT/'tutorials/math_solver/03_gauss_newton_lm.ipynb'
nb=nbformat.read(path,as_version=4)
class InlineShell(InteractiveShell):
    def enable_gui(self,gui=None):return None
shell=InlineShell.instance();shell.enable_matplotlib('inline')
outputs=[]
class Stream(io.TextIOBase):
    def __init__(self,name):self.name=name
    def write(self,s):
        if s:
            if outputs and outputs[-1].output_type=='stream' and outputs[-1].name==self.name:
                outputs[-1].text+=s
            else:outputs.append(nbformat.v4.new_output('stream',name=self.name,text=s))
        return len(s)
    def flush(self):pass
def publish(data,metadata=None,**kwargs):
    outputs.append(nbformat.v4.new_output('display_data',data=json.loads(json.dumps(data)),metadata=metadata or {}))
shell.display_pub.publish=publish
count=0
for index,cell in enumerate(nb.cells):
    if cell.cell_type!='code':continue
    count+=1;outputs=[]
    print('Executing',count,'cell',index,flush=True)
    with contextlib.redirect_stdout(Stream('stdout')),contextlib.redirect_stderr(Stream('stderr')):
        result=shell.run_cell(cell.source,store_history=False)
    cell.outputs=outputs;cell.execution_count=count
    err=result.error_in_exec or result.error_before_exec
    if err:
        cell.outputs.append(nbformat.v4.new_output('error',ename=type(err).__name__,evalue=str(err),traceback=traceback.format_exception(err)))
        nbformat.write(nb,path)
        if 'ls_results' in shell.user_ns:
            for method,item in shell.user_ns['ls_results'].items():
                print('Least-squares diagnostic:',method,item['x'],item['converged'],item['reason'])
                print(item['trials'].tail(5).to_string(index=False))
        raise err
summary=shell.user_ns['VALIDATION_SUMMARY']
nb.metadata.vtsimnx_tutorial.validation={
    'all_cells_passed':True,'executed_code_cells':count,
    'execution':'Fresh Python process with IPython inline capture; no Colab browser execution',
    **summary}
nbformat.validate(nb);nbformat.write(nb,path)
(ROOT/'execution_summary.json').write_text(json.dumps({'code_cells':count,**summary},indent=2))
print('EXECUTED',count,'cells',path.stat().st_size,'bytes')
print(json.dumps(summary,indent=2))
