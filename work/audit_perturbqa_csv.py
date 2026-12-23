"""PerturbQA feasibility audit. No model calls, no generated biological records.
Usage: python audit_perturbqa.py --repo PATH --out PATH
Run only with the official GitHub repository extracted locally.
"""
import argparse, collections, csv, hashlib, importlib, json, random, sqlite3, sys
from pathlib import Path


def audit(repo: Path, out: Path, fixture=False):
    out.mkdir(parents=True, exist_ok=True)
    # Read the same official CSVs directly; avoid optional ML dependencies.
    data_dir = repo / 'perturbqa' / 'datasets'
    def csv_loader(cell, metric):
        path=data_dir/f'{cell}-{metric}.csv'
        groups={'train':[], 'test':[]}
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader=csv.DictReader(f)
            assert set(reader.fieldnames)=={'pert','gene','label','split'}, reader.fieldnames
            for line,row in enumerate(reader, start=2):
                row['_source']=f'perturbqa/datasets/{path.name}:line:{line}'
                groups[row['split']].append(row)
        return groups
    loaders={metric:(lambda cell, metric=metric:csv_loader(cell, metric)) for metric in ('de','dir')}
    if fixture: raise ValueError('This entry point is for the actual official CSVs only')
    db = out / 'perturbqa_audit.sqlite'
    if db.exists():
        raise FileExistsError(f'Output already exists: {db}; choose a fresh --out directory')
    conn = sqlite3.connect(db)
    conn.executescript('''
    CREATE TABLE records (cell TEXT NOT NULL, measurement TEXT NOT NULL,
      pert TEXT NOT NULL, gene TEXT NOT NULL, label INTEGER NOT NULL,
      source TEXT NOT NULL, PRIMARY KEY(cell,measurement,pert,gene)) WITHOUT ROWID;
    CREATE TABLE conflicts (cell TEXT,measurement TEXT,pert TEXT,gene TEXT,old_label INTEGER,new_label INTEGER,source TEXT);
    ''')
    counts = {}
    for cell in ('k562','rpe1'):
        for measurement, loader in loaders.items():
            dataset = loader(cell)
            stat = collections.Counter()
            for split, records in dataset.items():
                stat[f'rows_{split}'] = len(records)
                batch = []
                for i, row in enumerate(records):
                    try:
                        pert, gene, label = str(row['pert']).strip(), str(row['gene']).strip(), int(row['label'])
                        if not pert or not gene or label not in (0,1): raise ValueError('invalid key/label')
                    except (KeyError, TypeError, ValueError):
                        stat['invalid'] += 1
                        continue
                    key = (cell, measurement, pert, gene)
                    source = row['_source']
                    batch.append((*key,label,source))
                    stat[f'label_{label}'] += 1
                    if len(batch) >= 10000:
                        insert(conn, batch, stat); batch.clear()
                if batch: insert(conn, batch, stat)
                conn.commit()
            stat['unique_records'], stat['unique_perturbations'], stat['unique_response_genes'] = conn.execute('SELECT COUNT(*),COUNT(DISTINCT pert),COUNT(DISTINCT gene) FROM records WHERE cell=? AND measurement=?',(cell,measurement)).fetchone()
            counts[f'{cell}/{measurement}'] = dict(stat)
            print(f'{cell}/{measurement}: {dict(stat)}',flush=True)
            del dataset
    summary = {'counts':counts,'data_source':('ARTIFICIAL SMOKE FIXTURE, NOT BIOLOGICAL DATA' if fixture else 'Genentech/PerturbQA official distribution'),'is_test_fixture':fixture,'comparison':{}, 'thresholds':{'T1':10,'T2':10,'T3':10}}
    summary['source_sha256']={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in sorted(data_dir.glob('*.csv')) if p.name in {'k562-de.csv','k562-dir.csv','rpe1-de.csv','rpe1-dir.csv'}}
    conn.execute('CREATE INDEX gene_lookup ON records(cell,measurement,gene,pert)')
    rng = random.Random(20261221)
    examples = {'T1':[], 'T2':[], 'T3':[]}
    for metric in ('de','dir'):
        cross = conn.execute('''SELECT COUNT(*),COUNT(DISTINCT a.pert),COUNT(DISTINCT a.gene),SUM(a.label=b.label),SUM(a.label!=b.label)
        FROM records a JOIN records b ON b.cell='rpe1' AND b.measurement=a.measurement AND b.pert=a.pert AND b.gene=a.gene
        WHERE a.cell='k562' AND a.measurement=?''',(metric,)).fetchone()
        summary['comparison'][metric] = dict(zip(['matched_pairs','shared_perturbations','shared_response_genes','matching_labels','different_labels'],cross))
        candidates = conn.execute('''SELECT a.pert,COUNT(*) n FROM records a JOIN records b
        ON b.cell='rpe1' AND b.measurement=a.measurement AND b.pert=a.pert AND b.gene=a.gene
        WHERE a.cell='k562' AND a.measurement=? GROUP BY a.pert HAVING COUNT(*)>=3 ORDER BY a.pert''',(metric,)).fetchall()
        summary['comparison'][metric]['cross_context_perturbations_with_3plus_genes']=len(candidates)
        if metric=='dir':
            rng.shuffle(candidates)
            for pert,_ in candidates[:10]:
                pairs=conn.execute('''SELECT a.gene,a.label,b.label,a.source,b.source FROM records a JOIN records b
                ON b.cell='rpe1' AND b.measurement=a.measurement AND a.pert=b.pert AND a.gene=b.gene
                WHERE a.cell='k562' AND a.measurement='dir' AND a.pert=? ORDER BY a.gene LIMIT 5''',(pert,)).fetchall()
                examples['T3'].append({'target':pert,'cell_lines':['k562','rpe1'],'observations':[dict(zip(['gene','k562_label','rpe1_label','k562_source','rpe1_source'],x)) for x in pairs]})
    # T1: distinct targets with real direction labels.
    targets=[x[0] for x in conn.execute("SELECT DISTINCT pert FROM records WHERE cell='k562' AND measurement='dir' ORDER BY pert")]
    rng.shuffle(targets)
    for pert in targets[:10]:
        rows=conn.execute("SELECT gene,label,source FROM records WHERE cell='k562' AND measurement='dir' AND pert=? ORDER BY gene LIMIT 3",(pert,)).fetchall()
        examples['T1'].append({'cell':'k562','target':pert,'observations':[dict(zip(['gene','label','source'],x)) for x in rows]})
    # T2: deterministic random sampling with verified intersections, not an exhaustive count.
    for cell in ('k562','rpe1'):
        targets=[x[0] for x in conn.execute("SELECT DISTINCT pert FROM records WHERE cell=? AND measurement='dir' ORDER BY pert",(cell,))]
        seen=set(); n=0; tried=0
        while len(targets)>=2 and tried<1000 and n<5:
            p,q=sorted(rng.sample(targets,2)); tried+=1
            if (p,q) in seen: continue
            seen.add((p,q))
            rows=conn.execute('''SELECT a.gene,a.label,b.label,a.source,b.source FROM records a JOIN records b
              ON b.cell=a.cell AND b.measurement=a.measurement AND b.pert=? AND a.gene=b.gene
              WHERE a.cell=? AND a.measurement='dir' AND a.pert=? ORDER BY a.gene LIMIT 5''',(q,cell,p)).fetchall()
            if len(rows)<3: continue
            examples['T2'].append({'cell':cell,'targets':[p,q],'observations':[dict(zip(['gene','target_a_label','target_b_label','target_a_source','target_b_source'],x)) for x in rows]}); n+=1
    summary['observed_candidate_tasks']={k:len(v) for k,v in examples.items()}
    summary['conflicting_records']=conn.execute('SELECT COUNT(*) FROM conflicts').fetchone()[0]
    summary['invalid_records']=sum(x.get('invalid',0) for x in counts.values())
    summary['direction_label_without_positive_de'] = conn.execute('''SELECT COUNT(*) FROM records d LEFT JOIN records e
        ON e.cell=d.cell AND e.measurement='de' AND e.pert=d.pert AND e.gene=d.gene
        WHERE d.measurement='dir' AND (e.label IS NULL OR e.label!=1)''').fetchone()[0]
    summary['passes_count_gate']=all(len(examples[k])>=v for k,v in summary['thresholds'].items()) and not summary['conflicting_records'] and not summary['invalid_records']
    # Source data absence is not an observed no-change outcome. Labels remain native integers.
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'verified_candidates.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    conn.close()


def insert(conn, batch, stat):
    for rec in batch:
        cur=conn.execute('INSERT OR IGNORE INTO records VALUES (?,?,?,?,?,?)',rec)
        if cur.rowcount==0:
            old=conn.execute('SELECT label FROM records WHERE cell=? AND measurement=? AND pert=? AND gene=?',rec[:4]).fetchone()
            if old[0]!=rec[4]:
                conn.execute('INSERT INTO conflicts VALUES (?,?,?,?,?,?,?)',(*rec[:4],old[0],rec[4],rec[5])); stat['conflicts']+=1
            else: stat['duplicate_same_label']+=1

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--fixture',action='store_true')
    args=p.parse_args(); audit(args.repo.resolve(),args.out.resolve(),args.fixture)

