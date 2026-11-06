BASE60 cs20 yes 55/60 = 91.7% [81.9, 96.4] | partial 5 | no 0
BASE60 cs20 readability {'effortful': 49, 'split:easy|effortful': 3, 'easy': 8}
BASE60 wd30 yes 18/60 = 30.0% [19.9, 42.5] | partial 36 | no 6/60 = 10.0% [4.7, 20.1]
pop:T_cs20_breaks n 28 label1 28 | cs20 yes 22/28 = 78.6% [60.5, 89.8] | partial 6 no 0 | readability {'effortful': 26, 'easy': 1, 'split:easy|effortful': 1} | contest/incons 25
pop:T_cs20_corrects n 14 label1 1 | cs20 yes 13/14 = 92.9% [68.5, 98.7] | partial 1 no 0 | readability {'effortful': 12, 'split:easy|effortful': 1, 'easy': 1} | contest/incons 4
pop:T_wd30_breaks validation_000078 1 wd30 yes assess inconsistent_with_definition | fusion wd30 0/0/0
pop:T_wd30_breaks validation_000235 1 wd30 yes assess inconsistent_with_definition | fusion wd30 0/0/0
pop:T_wd30_breaks validation_000252 0 wd30 partial assess consistent_boundary | fusion wd30 1/1/1
pop:T_wd30_corrects validation_000233 0 wd30 partial assess consistent_clear | fusion wd30 0/0/0
pop:T_notext_breaks n 40 label1 40 | img alone yes 39/40 = 97.5% [87.1, 99.6] | key text all in crop 17/40 = 42.5% [28.5, 57.8] | legible {'split:partly|yes': 2, 'yes': 31, 'partly': 7} | text alone yes 21 | textMLP ok 37 | contest/incons 37
pop:T_notext_corrects n 15 label1 1 | img alone yes 14/15 = 93.3% [70.2, 98.8] | key text all in crop 7/15 = 46.7% [24.8, 69.9] | legible {'yes': 13, 'partly': 2} | text alone yes 6 | textMLP ok 2 | contest/incons 3
GRAY40 final=0 37/40 = 92.5% [80.1, 97.4] | consistent 36 | text alone yes 17/40 = 42.5% [28.5, 57.8] partial 20 no 2 | textMLP clean maj 0 18/40 = 45.0% [30.7, 60.2] | imgMLP clean maj 0 27 | fusion gray {'1/1/1': 40}
GRAY40 text alone yes AND textMLP maj 0: 10
BASE60 occ covers text 35/60 = 58.3% [45.7, 69.9] | face 51/60 = 85.0% [73.9, 91.9] | key cue yes/partly 37/60 = 61.7% [49.0, 72.9] | yes 4 | background only 0
OCC RESCUE8 key cue yes/partly 7 yes 2 | covers text 7 | label1 4 | contest/incons 4 ['validation_000047:1', 'validation_000149:1', 'validation_000233:0', 'validation_000267:0', 'validation_000394:0', 'validation_000545:1', 'validation_000605:0', 'validation_000698:1']
BASE60 OCR exact 46/60 = 76.7% [64.6, 85.6] minor 14 major 0/60 = 0.0% [0.0, 6.0] | watermark/ui 32/60 = 53.3% [40.9, 65.4] | extra not in image 1 | missing visible 0
ALL181 OCR major [('validation_000404', 'major_errors'), ('validation_000481', 'major_errors')] | extra not in image [('validation_000403', 'memegen'), ('validation_000551', 'MD'), ('validation_000663', 'HALOS')]
BASE60 key text all in crop 23/60 = 38.3% [27.1, 51.0] part 35 none 2 | part/none 37/60 = 61.7% [49.0, 72.9] | legible {'yes': 52, 'not_applicable': 2, 'split:no|partly': 1, 'partly': 4, 'split:partly|yes': 1}
pop:V_clean_fusion_helps 4 label1 2 | final=label 3 | contest/incons 1 | final strict 1 1
pop:V_clean_fusion_hurts 12 label1 10 | final=label 2 | contest/incons 10 | final strict 1 0
ALL181 assessment {'consistent_boundary': 25, 'consistent_clear': 56, 'contestable': 38, 'inconsistent_with_definition': 62} | by label: {'0': {'consistent_boundary': 19, 'consistent_clear': 54, 'contestable': 10, 'inconsistent_with_definition': 1}, '1': {'contestable': 28, 'inconsistent_with_definition': 61, 'consistent_clear': 2, 'consistent_boundary': 6}}
ALL181 label x final strict {('0', '0'): 74, ('1', '0'): 89, ('0', '1'): 10, ('1', '1'): 8}
BASE class1 boundary {'needs_background_knowledge': 14, 'humor_vs_sarcasm': 14, 'mocking_without_irony': 13, 'depends_on_image': 13, 'criticism_or_hypocrisy_vs_sarcasm': 5, 'offensive_or_insult_vs_sarcasm': 3, 'wholesome_or_motivational': 1, 'ocr_or_attached_text': 1}
BASE class0 boundary {'mocking_without_irony': 7, 'depends_on_image': 5, 'needs_background_knowledge': 5, 'none': 4, 'offensive_or_insult_vs_sarcasm': 2, 'humor_vs_sarcasm': 1, 'ocr_or_attached_text': 1}
BASE humor yes: class1 29 class0 27
BASE mocking yes: class1 17 class0 13
BASE strict 1: class1 4 class0 5
BASE strict-or-ambiguous: class1 8 class0 5
BASE source {('0', 'blind_agreement'): 17, ('0', 'adjudicated'): 13, ('1', 'adjudicated'): 26, ('1', 'blind_agreement'): 4}
