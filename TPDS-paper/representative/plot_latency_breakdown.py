"""Draw Figure 6 at 88 mm. All positions are illustrative, in points."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Polygon

out = Path(__file__).resolve().parent / 'figs' / 'E2E-Latency-Breakdown-single-column.svg'
mpl.rcParams.update({'font.family':'DejaVu Sans', 'svg.fonttype':'none',
                     'svg.hashsalt':'latency6', 'pdf.fonttype':42})
width, height = 88 / 25.4 * 72, 128
fig = plt.figure(figsize=(width/72, height/72))
ax = fig.add_axes([0,0,1,1], xlim=(0,width), ylim=(height,0))
ax.axis('off')
ink, gray, blue = '#20354b', '#607487', '#235893'
a, b = 64, 246
tasks = [(123,139),(139,155),(175,191),(211,227)]
s,e = tasks[0][0],tasks[-1][1]
# End of each host stage is the start of the next stage for that operator.
ops = [(80,90,101,111,122),(92,103,115,126,138),
       (108,124,141,157,174),(128,147,167,189,210)]
assert a < ops[0][0] < s < e < b
assert all(t[-1] <= d[0] for t,d in zip(ops,tasks))
assert all(x[1] <= y[0] for x,y in zip(tasks,tasks[1:]))
assert all(x[i+1]<=y[i] for x,y in zip(ops,ops[1:]) for i in range(4))

def label(x,y,t,size=7.4,color=ink,bold=False,align='center',**kw):
    ax.text(x,y,t,fontsize=size,color=color,ha=align,va='center',
            weight='bold' if bold else 'normal',**kw)

def rule(x,y,u,v,c='#c3cfdb',dash=False,lw=.48):
    ax.plot([x,u],[y,v],color=c,lw=lw,ls=(0,(2,1.8)) if dash else '-',
            solid_capstyle='butt',zorder=0)

def bar(x,u,y,h,fill,stroke,t,c=ink,sz=7.2):
    ax.add_patch(Rectangle((x,y-h/2),u-x,h,fc=fill,ec=stroke,lw=.5))
    label((x+u)/2,y,t,sz,c)

label(1,11,'Time',8,ink,True,'left')
rule(a,13,247,13,gray,lw=.7)
ax.add_patch(Polygon([(249,13),(245,11.4),(245,14.6)],fc=gray))
for x,t in zip([a,s,e,b],'aseb'):
    label(x,5.2,t,8.5,ink,style='italic')
    rule(x,11,x,15,gray,lw=.7)
    rule(x,15,x,110,'#859bad',True)
label(5,44.5,'Host',8,ink,True,rotation=90)
rule(11,20,11,69)
# The interval before the first PyTask is included in Pre.
fills=['#e1edfb','#d0f1ea','#ffead1','#eae5f9']
strokes=['#608db9','#439480','#cd9042','#8b7bb5']
for i,t in enumerate(['PyTask','FrontendTask','DeviceTask','LaunchTask']):
    y=23.5+14*i
    label(61,y,t,7.1,ink,False,'right')
    rule(a,y,b,y,'#d6e0e8')
    for j,times in enumerate(ops):
        bar(times[i],times[i+1],y,10.8,fills[j],strokes[j],'ABCD'[j])
for times,(x,u) in zip(ops,tasks):
    rule(times[-1]-.5,71,x,80,gray,lw=.65)
    ax.add_patch(Polygon([(x,82),(x-1.8,78.5),(x+1.5,78.5)],fc=gray))
label(1,89,'NPU',8,ink,True,'left')
rule(a,89,b,89)
parts=[(a,s,'Pre')]
for j,(x,u) in enumerate(tasks):
    bar(x,u,89,13,blue,'white','D'+str(j+1),'white',7.6)
    if parts[-1][1]<x:
        parts.append((parts[-1][1],x,'Gap'))
    if parts[-1][2]=='Dev':
        parts[-1]=(parts[-1][0],u,'Dev')
    else:
        parts.append((x,u,'Dev'))
parts.append((e,b,'Post'))
label(1,116,'Breakdown',8,ink,True,'left')
colors={'Pre':('#f9e6d7','#ba8d70'),'Dev':('#dceafa','#6391bd'),
        'Gap':('#f1f3f6','#98a6b4'),'Post':('#dcefe6','#72a28b')}
for x,u,t in parts:
    if x not in (a,s,e): rule(x,96,x,109,gray,True)
    bar(x,u,116,15,*colors[t],t,sz=6.95)
fig.savefig(out,metadata={'Date':None,'Title':'PyNative host pipeline and end-to-end latency',
    'Description':'A–D denote operators. Pre includes preparation before the first PyTask. Four host stages overlap across operators. Device tasks D1–D4 run sequentially. D1 and D2 form one continuous active interval.'})
fig.savefig(out.with_suffix('.png'),dpi=360)
out.write_text('\n'.join(row.rstrip() for row in out.read_text().splitlines())+'\n')
