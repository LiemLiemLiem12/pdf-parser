#!/usr/bin/env python3
"""Convert cnamuangtoun/resume-job-description-fit to ConFit v1 IntelliPro format.
Usage: python prepare_confit_dataset.py --output dataset/IntelliPro_custom
Optional offline input: --csv train.csv test.csv
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SOURCE = 'cnamuangtoun/resume-job-description-fit'
R = ['user_id','education','experiences','location','preferred_locations','industry','languages','skills','projects']
J = ['jd_no','Job Title','Job Description/Responsibilities','Job Location','Job Position Type','Required Qualifications/Skills','Preferred Qualifications/Skills','Company Name','Company Description','Company Location']
KEY = ['user_id','jd_no']
MISSING = 'UNKNOWN'
LABELS = {'good fit':1,'no fit':0}

def normalize(text):
    return re.sub(r'\s+', ' ', str(text)).strip()

def uid(text, prefix):
    return prefix + hashlib.sha256(normalize(text).encode()).hexdigest()[:24]

def sections(text, headings):
    # Conservative line-oriented extraction: never invent values from text.
    pattern = r'(?im)^\s*(' + '|'.join(map(re.escape, headings)) + r')\s*(?::\s*|\n|$)'
    hits = list(re.finditer(pattern, text))
    result = {}
    for i, hit in enumerate(hits):
        value = text[hit.end():hits[i+1].start() if i+1 < len(hits) else len(text)].strip()
        if value:
            key = headings[hit.group(1).lower()]
            result[key] = '\n'.join(filter(None, [result.get(key), value]))
    return result

def resume_record(text):
    fields = dict.fromkeys(R[1:], MISSING)
    fields.update(sections(text, {'education':'education','skills':'skills','technical skills':'skills','projects':'projects','languages':'languages','work experience':'experiences','experience':'experiences','professional experience':'experiences','summary':'experiences','professional summary':'experiences'}))
    # Keep full source text in the main field to avoid losing unlabeled sections.
    fields['experiences'] = text
    return {'user_id':uid(text,'R_'), **fields}

def job_record(text):
    fields = dict.fromkeys(J[1:], MISSING)
    fields.update(sections(text, {'job title':'Job Title','title':'Job Title','location':'Job Location','employment type':'Job Position Type','requirements':'Required Qualifications/Skills','qualifications':'Required Qualifications/Skills','required qualifications':'Required Qualifications/Skills','preferred qualifications':'Preferred Qualifications/Skills','company name':'Company Name','about us':'Company Description','company description':'Company Description','responsibilities':'Job Description/Responsibilities','job description':'Job Description/Responsibilities'}))
    fields['Job Description/Responsibilities'] = text
    return {'jd_no':uid(text,'J_'), **fields}

def ranking(frame, query, item, field):
    result = {}
    for q, group in frame.groupby(query, sort=True):
        if set(group.satisfied) != {0,1}:
            continue
        group = group.sort_values(item)
        result[q] = {field:group[item].tolist(), 'satisfied':group.satisfied.astype(int).tolist()}
    return result

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='dataset/IntelliPro_custom')
    p.add_argument('--csv', nargs='+', help='Local source CSVs instead of Hugging Face')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.csv:
        frames = [pd.read_csv(path) for path in args.csv]
    else:
        from datasets import load_dataset
        ds = load_dataset(SOURCE)
        frames = [ds[k].to_pandas() for k in ds]
    raw = pd.concat(frames, ignore_index=True)
    data = raw[['resume_text','job_description_text','label']].dropna().copy()
    data = data[data.resume_text.map(normalize).ne('') & data.job_description_text.map(normalize).ne('')].copy()
    data['label'] = data.label.astype(str).str.strip().str.lower()
    data['user_id'] = data.resume_text.map(lambda x: uid(x,'R_'))
    data['jd_no'] = data.job_description_text.map(lambda x: uid(x,'J_'))
    # Exclude all pairs with contradictory labels, including ambiguous labels.
    conflicts = data.groupby(KEY).label.transform('nunique').gt(1)
    n_conflicts = int(conflicts.sum())
    data = data.loc[~conflicts].copy()
    n_potential = int(data.label.eq('potential fit').sum())
    data = data[data.label.isin(LABELS)].copy()
    data['satisfied'] = data.label.map(LABELS).astype(int)
    n_before_dedup = len(data)
    data = data.drop_duplicates(KEY).sort_values(KEY).reset_index(drop=True)
    # New pair-level split, not the source's official split. Shared entities are allowed.
    train, holdout = train_test_split(data, test_size=.2, random_state=args.seed, stratify=data.satisfied)
    valid, test = train_test_split(holdout, test_size=.5, random_state=args.seed, stratify=holdout.satisfied)
    splits = {'train':train,'valid':valid,'test':test}
    for name, f in splits.items():
        if set(f.satisfied) != {0,1}:
            raise ValueError(f'{name} lacks one class')
    pairs = {name:set(map(tuple,f[KEY].itertuples(index=False,name=None))) for name,f in splits.items()}
    assert not (pairs['train'] & pairs['valid'] or pairs['train'] & pairs['test'] or pairs['valid'] & pairs['test'])
    rr = ranking(test,'jd_no','user_id','user_ids')
    rj = ranking(test,'user_id','jd_no','jd_nos')
    if not rr or not rj:
        raise ValueError('No mixed-label ranking queries in one direction. Inspect labels or revise split protocol; do not fabricate negatives.')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    resumes = pd.DataFrame([resume_record(x) for x in data.drop_duplicates('user_id').resume_text], columns=R)
    jobs = pd.DataFrame([job_record(x) for x in data.drop_duplicates('jd_no').job_description_text], columns=J)
    assert resumes.user_id.is_unique and jobs.jd_no.is_unique
    assert set(data.user_id) <= set(resumes.user_id) and set(data.jd_no) <= set(jobs.jd_no)
    resumes.to_csv(out/'all_resume_w_flattened_text.csv', index=False)
    jobs.to_csv(out/'all_jd.csv', index=False)
    for name, filename in [('train','train_labeled_data.jsonl'),('valid','valid_classification_data.jsonl'),('test','test_classification_data.jsonl')]:
        splits[name][KEY+['satisfied']].sort_values(KEY).to_json(out/filename, orient='records',lines=True,force_ascii=False)
    write_json(out/'rank_resume.json',rr)
    write_json(out/'rank_job.json',rj)
    report = {'source':SOURCE,'local_csv':args.csv,'seed':args.seed,'raw_rows':len(raw),'conflicting_label_rows_removed':n_conflicts,'potential_fit_rows_removed_after_conflict_filter':n_potential,'duplicate_binary_rows_removed':n_before_dedup-len(data),'usable_pairs':len(data),'unique_resumes':len(resumes),'unique_jobs':len(jobs),'split_protocol':'pooled, stratified pair-level 80/10/10; not a cold-start or official source split','splits':{name:{'pairs':len(f),'positive':int(f.satisfied.sum()),'negative':int((f.satisfied==0).sum()),'resumes':f.user_id.nunique(),'jobs':f.jd_no.nunique()} for name,f in splits.items()},'train_test_shared_resumes':len(set(train.user_id)&set(test.user_id)),'train_test_shared_jobs':len(set(train.jd_no)&set(test.jd_no)),'rank_resume_queries':len(rr),'rank_job_queries':len(rj),'ranking_protocol':'test-only observed pairs, at least one positive and one negative per query; no inferred negatives','feature_policy':'raw text in main field; recognized line headings optionally extracted; missing fields UNKNOWN; no augmentation','label_policy':'Good Fit=1, No Fit=0, Potential Fit excluded; not actual interview outcomes'}
    write_json(out/'dataset_report.json',report)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print('Output:',out.resolve())

if __name__=='__main__':
    main()
