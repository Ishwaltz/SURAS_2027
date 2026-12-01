from csv import DictReader
import math

from support import DATA, ROOT, WIDTHS

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LABELS=('±28.65°','±45°','±90°','±135°','±180°','Donor heading')
INK='#222222'
STYLE=('#a84132','#a06418','#6d4388','#297f76','#1d557b','#363636')
MARKERS=('o','s','^','D','v','x')
LINES=('-','--','-.',':',(0,(5,1,1,1)),(0,(2,1,2,1,4,1)))
W=17.18/2.54

def records(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(DictReader(f))

def finish(fig,name,target):
    target.mkdir(parents=True,exist_ok=True)
    fig.savefig(target/(name+'.png'),dpi=550)
    fig.savefig(target/(name+'.pdf'))
    plt.close(fig)

def dose(out):
    entries=records(out/'diagnostics/single-goal-completion-by-seed.csv')
    iv={r['name']:r for r in records(DATA/'statistics/width-study/intervals.csv')}
    xs=tuple(WIDTHS.values())
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(W,3.05))
    fig.subplots_adjust(left=.095,right=.982,bottom=.142,top=.882,wspace=.12)
    for ax,step,marker,color in zip(axes,[500000,1000000],['o','^'],['#216284','#914913'],strict=True):
        means=[]
        for arm,x in WIDTHS.items():
            rows=[r for r in entries if r['arm']==arm and int(r['steps'])==step]
            assert [int(r['seed']) for r in rows]==list(range(71001,71031))
            y=np.array([float(r['completion_pct']) for r in rows])
            offset=np.linspace(-2.8,2.8,30)
            row=iv[f'{arm}-{step}']
            mean,lo,hi=[100*float(row[k]) for k in ('estimate','low','high')]
            assert np.isclose(y.mean(),mean)
            means.append(mean)
            ax.scatter(x+offset,y,color=color,marker=marker,s=10,alpha=.59,linewidths=0,zorder=3,clip_on=False)
            ax.errorbar(x,mean,yerr=[[mean-lo],[hi-mean]],fmt=marker,ms=5.2,mfc='white',mec=INK,
                        ecolor=INK,capsize=2.7,elinewidth=.8,mew=1.0,clip_on=False,zorder=5)
        ax.plot(xs,means,color='#858585',linewidth=.75,ls='--',zorder=2)
        ax.set_title(f'{step:,} decisions', pad=12)
        ax.set(ylim=(0,100),xlim=(18,190),
               xticks=xs,xticklabels=('28.65°','45°','90°','135°','180°'),yticks=range(0,101,20))
        ax.grid(axis='y',color='#e7e7e7',lw=.55)
    axes[0].set_ylabel('Route completion (%)')
    fig.supxlabel('Reset heading half-width',x=.5,y=.014,fontsize=9)
    finish(fig,'figure-1-reset-heading-width',out/'figures')

def capture(out):
    rows=[r for r in records(out/'diagnostics/capture-by-heading-bin.csv') if int(r['steps'])==1000000 and r['population']=='later']
    fig,ax=plt.subplots(figsize=(W,3.35))
    fig.subplots_adjust(left=.095,right=.984,top=.885,bottom=.452)
    nums=[]
    for a, marker, line,c in zip((*WIDTHS,'heading'),MARKERS,LINES,STYLE,strict=True):
        arm=sorted([r for r in rows if r['arm']==a],key=lambda r:int(r['low_deg']))
        assert len(arm)==12
        sparse=np.array([int(r['entered'])<30 or int(r['unique_seeds'])<10 for r in arm])
        assert all((r['sparse']=='True')==s for r,s in zip(arm,sparse))
        x=np.array([float(r['low_deg'])+7.5 for r in arm])
        y=np.array([100*float(r['capture_fraction']) if r['capture_fraction'] else math.nan for r in arm])
        ax.plot(x,np.where(sparse,np.nan,y),marker=marker,color=c,ls=line,ms=2.9,lw=.94,clip_on=False)
        ax.scatter(x[sparse],y[sparse],c='#aaaaaa',marker=marker,s=9)
        nums.append([int(r['entered']) for r in arm])
    ax.axvspan(120,135,color='#ececec',zorder=0)
    ax.set(ylim=(0,102),xlim=(0,180),yticks=[0,25,50,75,100],xticks=np.arange(0,181,30),
           ylabel='Capture given activation (%)',xlabel='Absolute entry heading error (°)')
    ax.grid(color='#e5e5e5',lw=.5)
    # Use the same line style and marker code in the count rows as in the curve.
    row_y=.246
    left=.185
    dx=(.989-left)/12
    fig.text(.049,.283,'Entries (n)',ha='left',va='center',fontsize=7.1,fontweight='bold')
    from matplotlib.patches import Rectangle
    fig.add_artist(Rectangle((left+8*dx,.039),dx,.258,transform=fig.transFigure,facecolor='#eeeeee',edgecolor='none',zorder=0))
    for j in range(12):
        fig.text(left+(j+.5)*dx,.283,f'{j*15}–{(j+1)*15}',ha='center',va='center',fontsize=7.1,fontweight='bold')
    fig.add_artist(plt.Line2D([.012,.989],[.268,.268],color='#767676',lw=.55,transform=fig.transFigure))
    for i,label in enumerate(LABELS):
        yy=row_y-i*.0375
        fig.add_artist(plt.Line2D([.013,.044],[yy,yy],color=STYLE[i],ls=LINES[i],lw=.78,transform=fig.transFigure))
        fig.add_artist(plt.Line2D([.0285],[yy],marker=MARKERS[i],color=STYLE[i],ms=2.65,transform=fig.transFigure))
        fig.text(.049,yy,label,ha='left',va='center',fontsize=7.1)
        for j,n in enumerate(nums[i]):
            fig.text(left+(j+.5)*dx,yy,f'{n:,}',ha='center',va='center',fontsize=7.1)
    fig.add_artist(plt.Line2D([.012,.989],[.035,.035],color='#767676',lw=.55,transform=fig.transFigure))
    fig.text(.097,.966,'1,000,000 decisions  |  Gates 2–9 conditional on activation',ha='left',va='center',fontsize=9,fontweight='bold')
    finish(fig,'figure-2a-conditional-capture',out/'figures')


def join_capture_and_replays(out):
    from PIL import Image

    figure_path = ROOT / 'figures/archived-replays.png'
    with Image.open(figure_path) as source:
        maps=source.convert('RGB')
    with Image.open(out/'figures/figure-2a-conditional-capture.png') as source:
        capture_panel=source.convert('RGB')
    ratio=maps.width/capture_panel.width
    capture_panel=capture_panel.resize((maps.width,round(capture_panel.height*ratio)),Image.Resampling.LANCZOS)
    gap=round(maps.width*.013)
    result=Image.new('RGB',(maps.width,capture_panel.height+gap+maps.height),'white')
    result.paste(capture_panel,(0,0))
    result.paste(maps,(0,capture_panel.height+gap))
    result.save(out/'figures/figure-2-capture-and-archived-replays.png',dpi=(350,350))
    result.save(out/'figures/figure-2-capture-and-archived-replays.pdf',resolution=350.0)


def render(out):
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8.4,'axes.titlesize':9.5,
                         'axes.labelsize':8.6,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.linewidth':.62,'axes.axisbelow':True,'pdf.fonttype':42,
                         'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2,'ytick.major.pad':2})
    dose(out)
    capture(out)
    join_capture_and_replays(out)


