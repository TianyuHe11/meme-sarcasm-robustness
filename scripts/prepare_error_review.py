"""Prepare a manual review table and actual-processor comparisons for teaching."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from transformers import CLIPProcessor
from src.common.data import load_image

root=Path.cwd()
run=root/'outputs/image/20261001_clip_vitb32_seed42_zhihan_rtx3080'
out=run/'error_analysis/tutorial'
out.mkdir(parents=True,exist_ok=True)
with (run/'error_analysis/examples.csv').open(encoding='utf-8-sig',newline='') as f:
    examples=list(csv.DictReader(f))
columns=['sample_id','group','true_label','predicted_label','probability_1','my_initial_judgment','meme_meaning','important_text_cut_off','text_legible_after_preprocessing','possible_cause','evidence','certainty','proposed_check','reviewer']
with (out/'manual_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=columns)
    w.writeheader()
    for r in examples:
        row={k:r[k] for k in columns[:5]}
        row.update({k:'' for k in columns[5:]})
        w.writerow(row)
processor=CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32',revision='3d74acf',local_files_only=True)
mean=np.asarray(processor.image_processor.image_mean)[None,None,:]
std=np.asarray(processor.image_processor.image_std)[None,None,:]
manifest=[]
for sid in ['validation_000377','validation_000563','validation_000154']:
    row=next(r for r in examples if r['sample_id']==sid)
    paths=list((root.parent/'validation/images').glob(sid+'.*'))
    assert len(paths)==1
    img=load_image(str(paths[0]))
    values=processor(images=img,return_tensors='pt')['pixel_values']
    actual=np.clip(values[0].permute(1,2,0).numpy()*std+mean,0,1)
    fig,ax=plt.subplots(1,2,figsize=(10,6),layout='constrained')
    ax[0].imshow(img)
    w,h=img.size;s=min(w,h)
    ax[0].add_patch(patches.Rectangle(((w-s)/2,(h-s)/2),s,s,fill=False,edgecolor='lime',linewidth=2,linestyle='--'))
    ax[0].set_title('Original image\nGreen box: approximate crop area',fontsize=11)
    ax[1].imshow(actual,interpolation='nearest')
    ax[1].set_title('Actual CLIP processor input\n224 x 224 (normalization reversed for display)',fontsize=11)
    for a in ax:a.axis('off')
    fig.suptitle(f"{sid} | dataset label={row['true_label']} | prediction={row['predicted_label']} | P(sarcastic)={float(row['probability_1']):.4f}",fontsize=12)
    fig.savefig(out/f'{sid}_input_comparison.png',dpi=140)
    plt.close(fig)
    manifest.append({'sample_id':sid,'pixel_values_shape':list(values.shape),'processor':'official CLIPProcessor','revision':'3d74acf','extra_transforms':False})
(out/'processor_evidence.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Manual review: 32 cases (16 errors, 16 correct controls).')
print('Created three actual-processor comparison figures.')

# Chinese worksheet and uncluttered contact sheets for the walkthrough.
cn_headers=['样本编号','案例类型','数据集标签','模型预测','讽刺概率','我的初步判断','梗图表达的意思','重要文字是否被裁掉','缩小后文字是否清楚','疑似原因','具体证据','判断把握','后续验证方法','检查人']
type_names={'false_positive':'误报','false_negative':'漏报','true_positive':'正确识别讽刺','true_negative':'正确识别不讽刺'}
with (out/'人工检查记录.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(cn_headers)
    for row in examples:
        writer.writerow([row['sample_id'],type_names[row['group']],row['true_label'],row['predicted_label'],row['probability_1']]+['']*9)
for group in type_names:
    chosen=[r for r in examples if r['group']==group]
    fig,axes=plt.subplots(2,4,figsize=(16,10))
    fig.subplots_adjust(left=.015,right=.985,bottom=.02,top=.92,wspace=.12,hspace=.30)
    for ax,row in zip(axes.ravel(),chosen):
        paths=list((root.parent/'validation/images').glob(row['sample_id']+'.*'))
        im=load_image(str(paths[0])); w,h=im.size; s=min(w,h)
        ax.imshow(im)
        ax.add_patch(patches.Rectangle(((w-s)/2,(h-s)/2),s,s,fill=False,edgecolor='lime',linewidth=1.5,linestyle='--'))
        ax.set_title(f"{row['sample_id']}\nlabel={row['true_label']}, pred={row['predicted_label']}, P={float(row['probability_1']):.3f}",fontsize=10,pad=8)
        ax.axis('off')
    fig.suptitle(group.replace('_',' ').title()+' | Green square: approximate center crop',fontsize=15)
    fig.savefig(out/f'{group}_review.png',dpi=120)
    plt.close(fig)
print('Chinese worksheet and four clean galleries saved.')
