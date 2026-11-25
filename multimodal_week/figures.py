"""Export readable scientific figures; no new inference or image perturbation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import REVIEW, save_json, sha

LABELS={'fusion':'Fusion MLP','text_mlp':'Text MLP control','image_mlp':'Image MLP control',
        'image_linear':'Image linear','text_frozen':'Text frozen linear','text_finetuned':'Text fine-tuned'}
COLORS={'fusion':'#007C91','text_mlp':'#C25A00','image_mlp':'#6650A4','image_linear':'#8080A4',
        'text_frozen':'#AA536E','text_finetuned':'#61676E'}


def create(analysis, run, out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    agg=pd.read_csv(analysis/'aggregate.csv')
    metrics=pd.read_csv(analysis/'metrics.csv')
    paired=pd.read_csv(analysis/'paired_comparisons.csv')
    audit=json.loads((analysis/'audit.json').read_text())
    plt.rcParams.update({'font.size':12,'axes.titlesize':15,'axes.labelsize':12,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    def save(fig,name):
        fig.savefig(out/f'{name}.png',dpi=220,bbox_inches='tight',facecolor='white')
        fig.savefig(out/f'{name}.svg',bbox_inches='tight',facecolor='white')
        plt.close(fig)
    order=['text_frozen','text_finetuned','text_mlp','image_linear','image_mlp','fusion']
    fig,ax=plt.subplots(figsize=(10.5,5.5))
    for i,model in enumerate(order):
        row=agg[(agg.model==model)&(agg.condition=='clean')].iloc[0]
        mean=row.macro_f1_mean
        ax.errorbar(mean,i,xerr=[[mean-row.macro_f1_ci_low],[row.macro_f1_ci_high-mean]],fmt='o',color=COLORS[model],capsize=5,markersize=8,zorder=3)
        values=metrics[(metrics.model==model)&(metrics.condition=='clean')].macro_f1
        ax.scatter(values,np.full(len(values),i)-.17,marker='|',s=70,color=COLORS[model],alpha=.8)
        ax.text(.604,i,f'{mean:.3f}  (n={int(row.n_seeds)})',va='center',fontsize=11)
    ax.set(yticks=range(6),yticklabels=[LABELS[m] for m in order],xlabel='Validation macro-F1',xlim=(.425,.69),title='Clean performance: no clear gain over the image MLP')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    fig.text(.02,.015,'699 samples · dots: seed means · intervals: paired sample bootstrap 95% CI · small ticks: training seeds\nFixed selected checkpoints; intervals exclude retraining uncertainty. Fine-tuned text has only seed 42.',fontsize=10)
    fig.subplots_adjust(left=.23,right=.98,bottom=.23,top=.88)
    save(fig,'01_clean_comparison')
    fig,axes=plt.subplots(1,3,figsize=(14,5.2),sharey=True)
    kinds=['char_delete','char_substitute','word_delete']
    for ax,kind,title in zip(axes,kinds,['Character deletion','Character substitution','Word deletion']):
        for model in ['fusion','text_mlp','text_frozen','text_finetuned']:
            values=[]
            for rate in [0,5,10,20]:
                cond='clean' if rate==0 else f'{kind}_{rate}pct'
                # Formal text curves consistently use seed 42, including their clean anchor.
                if model in ('text_frozen','text_finetuned'):
                    value=metrics[(metrics.model==model)&(metrics.condition==cond)&(metrics.seed==42)].macro_f1.iloc[0]
                else:
                    value=agg[(agg.model==model)&(agg.condition==cond)].macro_f1_mean.iloc[0]
                values.append(value)
            ax.plot([0,5,10,20],values,'o-' if model in ('fusion','text_mlp') else 's--',color=COLORS[model],label=LABELS[model]+(' (3 seeds)' if model in ('fusion','text_mlp') else ' (seed 42)'),linewidth=2,markersize=5)
        ax.set(title=title,xlabel='Requested noise rate (%)',xticks=[0,5,10,20],ylim=(.20,.59));ax.grid(alpha=.18)
        ax.axhline(audit['majority_macro_f1'],color='#999999',linewidth=1,linestyle=':')
    axes[0].set_ylabel('Validation macro-F1')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,bbox_to_anchor=(.5,.08),frameon=False,fontsize=11)
    fig.suptitle('Same text inputs, different sensitivity to corruption',fontsize=18)
    fig.text(.02,.015,'Same 699 IDs and exact saved strings · noise seed 2026 · frozen checkpoints · dotted line: always-class-1 macro-F1\nNoisy formal text results have one training seed; these curves are descriptive, not a matched three-seed comparison.',fontsize=10)
    fig.subplots_adjust(left=.07,right=.98,bottom=.32,top=.82,wspace=.15)
    save(fig,'02_matched_text_noise')
    fig,axes=plt.subplots(1,2,figsize=(12,5.4),sharey=True)
    for ax,baseline,title in zip(axes,['image_mlp','text_mlp'],['Fusion minus image MLP','Fusion minus text MLP (text unchanged)']):
        for i,cond in enumerate(['clean','blur_sigma1','blur_sigma2','blur_sigma4']):
            row=paired[(paired.model_a=='fusion')&(paired.condition_a==cond)&(paired.model_b==baseline)]
            row=row[row.condition_b==('clean' if baseline=='text_mlp' else cond)].iloc[0]
            ax.errorbar(row.delta,i,xerr=[[row.delta-row.ci_low],[row.ci_high-row.delta]],fmt='o',color=COLORS[baseline],capsize=5,markersize=7)
            ax.annotate(f'{row.delta:+.3f}',(row.delta,i),xytext=(4,10),textcoords='offset points',fontsize=11)
        ax.axvline(0,color='#333333',linewidth=1)
        ax.set(title=title,xlabel='Paired difference in macro-F1',yticks=range(4),yticklabels=['Clean','Blur σ=1','Blur σ=2','Blur σ=4'],xlim=(-.09,.11),xticks=[-.05,0,.05,.10],ylim=(-.65,3.4))
        ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle('Fusion’s clean advantage over text is not established under blur',fontsize=16)
    fig.text(.02,.02,'Three fixed training seeds · same 699 samples · paired sample bootstrap 95% CIs (4,000 resamples)\nIntervals are conditional validation estimates and are not corrected for multiple comparisons.',fontsize=10)
    fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.79,wspace=.2)
    save(fig,'03_paired_blur_differences')
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.2))
    for ax,metric,title in zip(axes,['flip_rate_mean','mean_abs_probability_change_mean'],['Predicted-label changes','Mean absolute probability changes']):
        for model in ['fusion','text_mlp']:
            vals=[]
            for kind in kinds:
                vals.append(agg[(agg.model==model)&(agg.condition==f'{kind}_20pct')][metric].iloc[0])
            x=np.arange(3)+(0 if model=='fusion' else .36)
            ax.bar(x,vals,width=.34,color=COLORS[model],label=LABELS[model])
        ax.set(title=title,xticks=np.arange(3)+.18,xticklabels=['Delete chars','Replace chars','Delete words'],ylabel='Fraction' if 'flip' in metric else '|Δ P(class 1)|')
        ax.legend(frameon=False,fontsize=10);ax.grid(axis='y',alpha=.15)
    fig.suptitle('Stable macro-F1 does not imply unchanged predictions',fontsize=17)
    fig.text(.02,.015,'20% requested text noise · clean images held fixed · means over three training seeds · 699 validation samples\nWord deletion leaves 256/699 strings unchanged at 5%, 53 at 10%, and 9 at 20%.',fontsize=10)
    fig.subplots_adjust(left=.08,right=.98,bottom=.24,top=.79,wspace=.3)
    save(fig,'04_prediction_sensitivity')
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig,ax=plt.subplots(figsize=(14,4.8));ax.set(xlim=(0,14),ylim=(0,4.8));ax.axis('off')
    def box(x,y,w,h,text):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.03,rounding_size=.1',facecolor='#eef5f8',edgecolor='#b4cbd5'))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11)
    box(.1,2.8,1.6,.8,'Saved text\nclean / noisy')
    box(.1,1.1,1.6,.8,'Meme image\nunchanged')
    box(2.2,2.7,2.6,1,'DistilBERT (frozen)\nfirst token · 768-D\nmax length 128')
    box(2.2,1,2.6,1,'CLIP ViT-B/32 (frozen)\nvision pooler · 768-D')
    box(5.3,2.8,1.8,.8,'L2 normalize\ntext vector')
    box(5.3,1.1,1.8,.8,'L2 normalize\nimage vector')
    box(7.7,1.9,1.8,1,'Concatenate\n[text | image]')
    box(10,1.9,3.6,1,'MLP: 1536 → 512 → 2\nReLU · dropout 0.2\nsoftmax · threshold 0.5')
    for start,end in [((1.7,3.2),(2.2,3.2)),((1.7,1.5),(2.2,1.5)),((4.8,3.2),(5.3,3.2)),((4.8,1.5),(5.3,1.5)),((7.1,3.2),(7.7,2.6)),((7.1,1.5),(7.7,2.2)),((9.5,2.4),(10,2.4))]:
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='->',mutation_scale=15,color='#34495e',linewidth=1.5))
    ax.text(7,4.25,'Frozen encoders, trained fusion head',ha='center',fontsize=20,weight='bold')
    ax.text(7,.5,"This week's work: evaluation only · existing seed-42/43/44 heads · no training · no Test scoring",ha='center',fontsize=12)
    ax.text(7,.12,'Controls: text MLP and image MLP, each 768 → 512 → 2 with the same hidden width.',ha='center',fontsize=11)
    fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98)
    save(fig,'05_architecture')
    save_json(out/'figure_manifest.json',dict(analysis_audit_sha256=sha(analysis/'audit.json'),files={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
    print(f'Created 4 scientific plots (PNG + SVG) and architecture SVG in {out}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();create(args.analysis,args.run,args.out)
